"""
Static Baseline — No Autoscaling

Sets a fixed replica count for all scalable services and does nothing else.
This is the simplest baseline: measure system behavior with no scaling.
"""

import logging
import subprocess
from typing import Dict, List

logger = logging.getLogger(__name__)


class StaticBaseline:
    """Fixed replica count, no autoscaling."""

    def __init__(self, namespace: str, kubectl: str = "microk8s kubectl"):
        self.namespace = namespace
        self.kubectl = kubectl

    def setup(self, services: Dict, config: Dict):
        """
        Set all scalable services to fixed replica count.

        Args:
            services: Services dict from app_config.yaml
            config: Approach config with 'replicas' key
        """
        replicas = config.get("replicas", 1)
        logger.info(f"[STATIC] Setting all services to {replicas} replica(s)")

        # First remove any HPA that might exist
        self._run(f"delete hpa --all -n {self.namespace} --ignore-not-found=true")

        for svc_name, svc_config in services.items():
            if svc_config.get("scalable", False):
                self._run(
                    f"scale deployment {svc_name} --replicas={replicas} -n {self.namespace}"
                )
                logger.info(f"  {svc_name} → {replicas} replica(s)")

    def teardown(self, services: Dict):
        """Reset all services to 1 replica."""
        logger.info("[STATIC] Teardown — resetting to 1 replica")
        for svc_name, svc_config in services.items():
            if svc_config.get("scalable", False):
                self._run(
                    f"scale deployment {svc_name} --replicas=1 -n {self.namespace}"
                )

    def _run(self, cmd: str) -> bool:
        full = f"{self.kubectl} {cmd}"
        try:
            result = subprocess.run(
                full, shell=True, capture_output=True, text=True, timeout=30
            )
            if result.returncode != 0:
                logger.warning(f"Command failed: {full}\n  {result.stderr.strip()}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error running: {full}\n  {e}")
            return False
