"""
Single Experiment Runner

Executes one experiment: sets up an approach, generates a workload,
collects metrics, and saves results. This is the atomic unit of
the experiment matrix.
"""

import logging
import os
import sys
import time
from datetime import datetime
from typing import Dict

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amof.config_loader import load_framework_config, load_app_config
from amof.metrics.unified_collector import UnifiedCollector
from amof.baselines.static_baseline import StaticBaseline
from amof.baselines.hpa_baseline import HPABaseline
from amof.baselines.rule_based_baseline import RuleBasedBaseline
from experiments.workload_generator import WorkloadGenerator

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """
    Runs a single experiment end-to-end.

    Flow:
        1. Setup approach (static/HPA/rule-based/AMOF)
        2. Wait for warmup
        3. Start workload + metric collection simultaneously
        4. Wait for completion
        5. Cooldown
        6. Teardown approach
        7. Save data
    """

    def __init__(self, framework_config: Dict, app_config: Dict):
        self.fw_config = framework_config
        self.app_config = app_config
        self.namespace = app_config["app"]["namespace"]
        self.kubectl = app_config["app"].get("kubectl_prefix", "microk8s kubectl")
        self.services = app_config["services"]
        self.prometheus_url = framework_config["monitoring"]["prometheus_url"]

        # Initialize collector
        self.collector = UnifiedCollector(framework_config, app_config)

        # Initialize baselines
        self.baselines = {
            "STATIC": StaticBaseline(self.namespace, self.kubectl),
            "HPA": HPABaseline(self.namespace, self.kubectl),
            "RULE_BASED": RuleBasedBaseline(
                self.namespace, self.prometheus_url, self.kubectl
            ),
        }

        # Workload generator
        target_url = app_config["workload"]["external_url"]
        self.workload_gen = WorkloadGenerator(target_url)

    def run(
        self,
        approach_name: str,
        approach_config: Dict,
        workload_config: Dict,
        run_number: int,
        output_dir: str,
        execution_config: Dict = None,
    ) -> str:
        """
        Execute a single experiment.

        Args:
            approach_name: "STATIC", "HPA", "RULE_BASED", or "AMOF"
            approach_config: Config for this approach
            workload_config: Workload definition
            run_number: Run number (1-based)
            output_dir: Directory to save output CSV
            execution_config: Timing settings (warmup, cooldown, etc.)

        Returns: Path to the output CSV file
        """
        if execution_config is None:
            execution_config = {}

        warmup = execution_config.get("warmup_seconds", 60)
        cooldown = execution_config.get("cooldown_seconds", 30)
        workload_name = workload_config["name"]
        duration_sec = workload_config.get("duration_minutes", 10) * 60

        experiment_id = f"{approach_name}_{workload_name}_RUN{run_number}"
        output_path = os.path.join(output_dir, f"{experiment_id}.csv")

        logger.info("=" * 60)
        logger.info(f"EXPERIMENT: {experiment_id}")
        logger.info(f"  Approach: {approach_name}")
        logger.info(f"  Workload: {workload_name}")
        logger.info(f"  Run: {run_number}")
        logger.info(f"  Duration: {duration_sec}s")
        logger.info(f"  Output: {output_path}")
        logger.info("=" * 60)

        try:
            # Step 1: Setup approach
            logger.info(f"[1/6] Setting up {approach_name}...")
            self._setup_approach(approach_name, approach_config)

            # Step 2: Warmup
            logger.info(f"[2/6] Warmup ({warmup}s)...")
            time.sleep(warmup)

            # Step 3: Start workload
            logger.info(f"[3/6] Starting workload: {workload_name}...")
            self.workload_gen.start(workload_config)

            # Step 4: Run for the duration
            if approach_name == "RULE_BASED":
                self.baselines["RULE_BASED"].start()

            if approach_name == "AMOF":
                import threading

                logger.info(f"[4/6] Running AMOF controller + collecting metrics for {duration_sec}s...")

                # Start CSV collection in background thread
                csv_thread = threading.Thread(
                    target=self.collector.collect_continuous,
                    args=(duration_sec, output_path, experiment_id),
                    daemon=True,
                )
                csv_thread.start()

                # Run AMOF controller in main thread
                amof_summary = self._amof_controller.run(
                    duration_seconds=duration_sec,
                    output_dir=output_dir,
                    experiment_name=experiment_id,
                )
                csv_thread.join(timeout=duration_sec + 60)

                logger.info(
                    f"  AMOF: {amof_summary.get('total_adaptations', 0)} adaptations, "
                    f"avg_reward={amof_summary.get('avg_reward', 'N/A')}"
                )
            else:
                logger.info(f"[4/6] Collecting metrics for {duration_sec}s...")
                self.collector.collect_continuous(
                    duration_seconds=duration_sec,
                    output_path=output_path,
                    experiment_name=experiment_id,
                )

            # Step 5: Stop workload and wait for cooldown
            logger.info(f"[5/6] Cooldown ({cooldown}s)...")
            self.workload_gen.stop()
            if approach_name == "RULE_BASED":
                self.baselines["RULE_BASED"].stop()
            time.sleep(cooldown)

            # Step 6: Teardown
            logger.info(f"[6/6] Teardown {approach_name}...")
            self._teardown_approach(approach_name)

            logger.info(f"✓ COMPLETE: {experiment_id} → {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"✗ FAILED: {experiment_id} — {e}")
            # Ensure cleanup happens even on failure
            try:
                self.workload_gen.stop()
                if approach_name == "RULE_BASED":
                    self.baselines["RULE_BASED"].stop()
                self._teardown_approach(approach_name)
            except Exception:
                pass
            raise

    def _setup_approach(self, name: str, config: Dict):
        """Setup the specified approach."""
        if name in self.baselines:
            self.baselines[name].setup(self.services, config)
        elif name == "AMOF":
            # Remove any HPA, reset to 1 replica
            static = StaticBaseline(self.namespace, self.kubectl)
            static.setup(self.services, {"replicas": 1})

            # Initialize AMOF controller
            rfc_path = config.get("rfc_model_path", "")
            dqn_path = config.get("dqn_model_path", "")

            if not rfc_path or not dqn_path:
                raise ValueError(
                    "AMOF requires rfc_model_path and dqn_model_path in approach config"
                )

            from amof.controller import AMOFController
            self._amof_controller = AMOFController(
                framework_config=self.fw_config,
                app_config=self.app_config,
                rfc_model_path=rfc_path,
                dqn_model_path=dqn_path,
            )
            logger.info("[AMOF] Controller initialized with pre-trained models")
        else:
            raise ValueError(f"Unknown approach: {name}")

    def _teardown_approach(self, name: str):
        """Teardown the specified approach."""
        if name in self.baselines:
            self.baselines[name].teardown(self.services)
        elif name == "AMOF":
            if hasattr(self, '_amof_controller'):
                self._amof_controller.reset()
            static = StaticBaseline(self.namespace, self.kubectl)
            static.teardown(self.services)


def main():
    """Run a single experiment from command line."""
    import argparse

    parser = argparse.ArgumentParser(description="Run a single AMOF experiment")
    parser.add_argument("--framework-config", required=True)
    parser.add_argument("--app-config", required=True)
    parser.add_argument("--approach", required=True,
                        choices=["STATIC", "HPA", "RULE_BASED", "AMOF"])
    parser.add_argument("--workload", required=True,
                        help="Workload name (e.g., W1_NORMAL)")
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    fw_config = load_framework_config(args.framework_config)
    app_config = load_app_config(args.app_config)

    # Find approach config from a default set
    approach_defaults = {
        "STATIC": {"replicas": 1},
        "HPA": {"cpu_target_utilization": 70, "min_replicas": 1, "max_replicas": 5},
        "RULE_BASED": {
            "rules": [
                {"condition": "cpu > 0.80", "action": "scale_up", "delta": 1},
                {"condition": "cpu < 0.30", "action": "scale_down", "delta": 1},
                {"condition": "memory > 0.85", "action": "scale_up", "delta": 1},
            ],
            "min_replicas": 1, "max_replicas": 5,
        },
        "AMOF": {
            "use_rfc": True, "use_dqn": True,
            "rfc_model_path": "case_studies/online_boutique/data/models/rfc_model.joblib",
            "dqn_model_path": "case_studies/online_boutique/data/models/dqn_model.pth",
        },
    }

    # Find workload config
    workload_defaults = {
        "W1_NORMAL": {"name": "W1_NORMAL", "duration_minutes": 10,
                       "concurrent_users": 100, "requests_per_second": 50,
                       "ramp_up_seconds": 30},
        "W2_STRESS": {"name": "W2_STRESS", "duration_minutes": 10,
                       "concurrent_users": 300, "requests_per_second": 150,
                       "ramp_up_seconds": 60},
        "W3_EXTREME": {"name": "W3_EXTREME", "duration_minutes": 10,
                        "concurrent_users": 500, "requests_per_second": 300,
                        "ramp_up_seconds": 60},
    }

    runner = ExperimentRunner(fw_config, app_config)
    os.makedirs(args.output_dir, exist_ok=True)

    runner.run(
        approach_name=args.approach,
        approach_config=approach_defaults[args.approach],
        workload_config=workload_defaults[args.workload],
        run_number=args.run,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
