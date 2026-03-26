"""
Rule-Based Baseline — Threshold-Based Autoscaling

Monitors CPU/memory and scales based on simple threshold rules:
  - CPU > 80% → scale up
  - CPU < 30% → scale down
  - Memory > 85% → scale up

Runs in a loop during the experiment, checking at fixed intervals.
"""

import logging
import subprocess
import time
import threading
from typing import Dict

import requests

logger = logging.getLogger(__name__)


class RuleBasedBaseline:
    """Threshold-based autoscaling with configurable rules."""

    def __init__(
        self,
        namespace: str,
        prometheus_url: str,
        kubectl: str = "microk8s kubectl",
    ):
        self.namespace = namespace
        self.prometheus_url = prometheus_url.rstrip("/")
        self.kubectl = kubectl
        self._running = False
        self._thread = None

    def setup(self, services: Dict, config: Dict):
        """
        Initialize rule-based scaling and start monitoring loop.

        Args:
            services: Services dict from app_config.yaml
            config: Approach config with rules and constraints
        """
        self.services = {
            name: cfg for name, cfg in services.items() if cfg.get("scalable", False)
        }
        self.rules = config.get("rules", [
            {"condition": "cpu > 0.80", "action": "scale_up", "delta": 1},
            {"condition": "cpu < 0.30", "action": "scale_down", "delta": 1},
            {"condition": "memory > 0.85", "action": "scale_up", "delta": 1},
        ])
        self.min_replicas = config.get("min_replicas", 1)
        self.max_replicas = config.get("max_replicas", 5)
        self.eval_interval = config.get("evaluation_interval_seconds", 30)

        # Remove any existing HPA
        self._run(f"delete hpa --all -n {self.namespace} --ignore-not-found=true")

        # Reset to 1 replica
        for svc_name in self.services:
            self._run(f"scale deployment {svc_name} --replicas=1 -n {self.namespace}")

        logger.info(
            f"[RULE_BASED] Setup: {len(self.rules)} rules, "
            f"eval every {self.eval_interval}s, replicas={self.min_replicas}-{self.max_replicas}"
        )

    def start(self):
        """Start the rule evaluation loop in a background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("[RULE_BASED] Monitoring loop started")

    def stop(self):
        """Stop the monitoring loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("[RULE_BASED] Monitoring loop stopped")

    def teardown(self, services: Dict):
        """Stop loop and reset replicas."""
        self.stop()
        logger.info("[RULE_BASED] Teardown — resetting replicas")
        for svc_name, svc_config in services.items():
            if svc_config.get("scalable", False):
                self._run(
                    f"scale deployment {svc_name} --replicas=1 -n {self.namespace}"
                )

    def _run_loop(self):
        """Main evaluation loop — runs until stop() is called."""
        while self._running:
            try:
                self._evaluate_rules()
            except Exception as e:
                logger.error(f"Rule evaluation error: {e}")
            time.sleep(self.eval_interval)

    def _evaluate_rules(self):
        """Check all rules against current metrics for all services."""
        for svc_name in self.services:
            cpu = self._get_cpu(svc_name)
            memory = self._get_memory(svc_name)
            current_replicas = self._get_replicas(svc_name)

            for rule in self.rules:
                condition = rule["condition"]
                action = rule["action"]
                delta = rule.get("delta", 1)

                triggered = False
                if "cpu" in condition:
                    threshold = float(condition.split(">")[-1].split("<")[-1].strip())
                    if ">" in condition and cpu > threshold:
                        triggered = True
                    elif "<" in condition and cpu < threshold:
                        triggered = True
                elif "memory" in condition:
                    threshold = float(condition.split(">")[-1].split("<")[-1].strip())
                    if ">" in condition and memory > threshold:
                        triggered = True
                    elif "<" in condition and memory < threshold:
                        triggered = True

                if triggered:
                    if action == "scale_up":
                        new = min(current_replicas + delta, self.max_replicas)
                    elif action == "scale_down":
                        new = max(current_replicas - delta, self.min_replicas)
                    else:
                        continue

                    if new != current_replicas:
                        self._run(
                            f"scale deployment {svc_name} --replicas={new} "
                            f"-n {self.namespace}"
                        )
                        logger.info(
                            f"  [RULE] {svc_name}: {condition} triggered → "
                            f"{action} {current_replicas}→{new}"
                        )
                    break  # Only apply first matching rule per service

    def _get_cpu(self, service: str) -> float:
        """Get current CPU utilization for a service (0-1 scale)."""
        query = (
            f'avg(rate(container_cpu_usage_seconds_total{{'
            f'namespace="{self.namespace}",pod=~"{service}.*",'
            f'container!="",container!="POD"}}[1m]))'
        )
        return self._prom_query_scalar(query)

    def _get_memory(self, service: str) -> float:
        """Get current memory utilization for a service (0-1 scale, normalized to 1GB)."""
        query = (
            f'avg(container_memory_working_set_bytes{{'
            f'namespace="{self.namespace}",pod=~"{service}.*",'
            f'container!="",container!="POD"}}) / 1073741824'
        )
        return self._prom_query_scalar(query)

    def _get_replicas(self, service: str) -> int:
        """Get current replica count."""
        full = (
            f"{self.kubectl} get deployment {service} -n {self.namespace} "
            f"-o jsonpath='{{.spec.replicas}}'"
        )
        try:
            result = subprocess.run(
                full, shell=True, capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                return int(result.stdout.strip())
        except Exception:
            pass
        return 1

    def _prom_query_scalar(self, query: str) -> float:
        """Execute a PromQL query that returns a single scalar."""
        try:
            resp = requests.post(
                f"{self.prometheus_url}/api/v1/query",
                data={"query": query},
                timeout=5,
            )
            data = resp.json()
            results = data.get("data", {}).get("result", [])
            if results:
                return float(results[0]["value"][1])
        except Exception as e:
            logger.debug(f"Prometheus query failed: {e}")
        return 0.0

    def _run(self, cmd: str) -> bool:
        full = f"{self.kubectl} {cmd}"
        try:
            result = subprocess.run(
                full, shell=True, capture_output=True, text=True, timeout=30
            )
            return result.returncode == 0
        except Exception:
            return False
