"""
Experiment Matrix Runner

Reads experiment_matrix.yaml and runs every combination of
approach × workload × run. Handles sequencing, gaps between
experiments, and progress tracking.

Usage:
    # Run all baseline experiments
    python experiments/run_matrix.py \
        --framework-config config/framework_config.yaml \
        --app-config case_studies/online_boutique/app_config.yaml \
        --experiment-matrix config/experiment_matrix.yaml \
        --output-dir case_studies/online_boutique/data/raw \
        --approaches STATIC,HPA,RULE_BASED

    # Run only AMOF
    python experiments/run_matrix.py ... --approaches AMOF

    # Run everything
    python experiments/run_matrix.py ... --approaches ALL
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amof.config_loader import load_framework_config, load_app_config, load_experiment_matrix
from experiments.run_single import ExperimentRunner
from experiments.workload_generator import WorkloadGenerator

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run AMOF experiment matrix")
    parser.add_argument("--framework-config", required=True)
    parser.add_argument("--app-config", required=True)
    parser.add_argument("--experiment-matrix", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--approaches", default="ALL",
        help="Comma-separated approach names or ALL"
    )
    parser.add_argument(
        "--workloads", default="ALL",
        help="Comma-separated workload names or ALL"
    )
    parser.add_argument("--start-run", type=int, default=1, help="Start from run N")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                os.path.join(args.output_dir, "experiment_log.txt"),
                mode="a",
            ),
        ],
    )

    # Load configs
    fw_config = load_framework_config(args.framework_config)
    app_config = load_app_config(args.app_config)
    matrix = load_experiment_matrix(args.experiment_matrix)

    # Filter approaches
    approaches = matrix["approaches"]
    if args.approaches != "ALL":
        selected = [a.strip() for a in args.approaches.split(",")]
        approaches = [a for a in approaches if a["name"] in selected]

    # Filter workloads
    workloads = matrix["workloads"]
    if args.workloads != "ALL":
        selected = [w.strip() for w in args.workloads.split(",")]
        workloads = [w for w in workloads if w["name"] in selected]

    runs = matrix["runs_per_combination"]
    execution = matrix.get("execution", {})
    gap = execution.get("inter_experiment_gap_seconds", 120)

    # Calculate total experiments
    total = len(approaches) * len(workloads) * (runs - args.start_run + 1)

    logger.info("=" * 60)
    logger.info("AMOF EXPERIMENT MATRIX")
    logger.info("=" * 60)
    logger.info(f"  App: {app_config['app']['name']}")
    logger.info(f"  Approaches: {[a['name'] for a in approaches]}")
    logger.info(f"  Workloads: {[w['name'] for w in workloads]}")
    logger.info(f"  Runs: {args.start_run} to {runs}")
    logger.info(f"  Total experiments: {total}")
    logger.info(f"  Output: {args.output_dir}")
    logger.info(f"  Gap between experiments: {gap}s")

    # Estimate total time
    avg_duration = sum(w.get("duration_minutes", 10) for w in workloads) / len(workloads)
    warmup = execution.get("warmup_seconds", 60)
    cooldown = execution.get("cooldown_seconds", 30)
    per_experiment_min = avg_duration + (warmup + cooldown + gap) / 60
    total_hours = (total * per_experiment_min) / 60
    logger.info(f"  Estimated time: ~{total_hours:.1f} hours")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("DRY RUN — printing experiment plan:")
        for approach in approaches:
            for workload in workloads:
                for run_num in range(args.start_run, runs + 1):
                    exp_id = f"{approach['name']}_{workload['name']}_RUN{run_num}"
                    logger.info(f"  {exp_id}")
        logger.info(f"Total: {total} experiments")
        return

    # Pre-flight check
    target_url = app_config["workload"]["external_url"]
    logger.info(f"Pre-flight check: testing {target_url}...")
    if not WorkloadGenerator.quick_test(target_url):
        logger.error("Pre-flight check FAILED — target not reachable. Aborting.")
        sys.exit(1)
    logger.info("Pre-flight check PASSED")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Track progress
    completed = []
    failed = []
    progress_file = os.path.join(args.output_dir, "progress.json")

    # Load existing progress if resuming
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            progress = json.load(f)
            completed = progress.get("completed", [])
            logger.info(f"Resuming: {len(completed)} experiments already completed")

    # Initialize runner
    runner = ExperimentRunner(fw_config, app_config)

    # Run the matrix
    current = 0
    for approach in approaches:
        for workload in workloads:
            for run_num in range(args.start_run, runs + 1):
                current += 1
                exp_id = f"{approach['name']}_{workload['name']}_RUN{run_num}"

                # Skip if already completed
                if exp_id in completed:
                    logger.info(f"[{current}/{total}] SKIP (already done): {exp_id}")
                    continue

                logger.info(f"\n[{current}/{total}] Running: {exp_id}")

                try:
                    output_path = runner.run(
                        approach_name=approach["name"],
                        approach_config=approach.get("config", {}),
                        workload_config=workload,
                        run_number=run_num,
                        output_dir=args.output_dir,
                        execution_config=execution,
                    )
                    completed.append(exp_id)
                    logger.info(f"  ✓ {exp_id} → {output_path}")

                except Exception as e:
                    failed.append({"id": exp_id, "error": str(e)})
                    logger.error(f"  ✗ {exp_id} FAILED: {e}")

                # Save progress after each experiment
                with open(progress_file, "w") as f:
                    json.dump({
                        "completed": completed,
                        "failed": failed,
                        "last_updated": datetime.utcnow().isoformat(),
                    }, f, indent=2)

                # Gap between experiments (skip after last)
                remaining = total - current
                if remaining > 0:
                    logger.info(f"  Waiting {gap}s before next experiment...")
                    time.sleep(gap)

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT MATRIX COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Completed: {len(completed)}/{total}")
    logger.info(f"  Failed: {len(failed)}")
    if failed:
        for f_item in failed:
            logger.info(f"    ✗ {f_item['id']}: {f_item['error']}")
    logger.info(f"  Data: {args.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
