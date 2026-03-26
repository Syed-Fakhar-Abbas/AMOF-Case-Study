"""
HPA Baseline — Kubernetes Horizontal Pod Autoscaler

Applies HPA resources for scalable services based on CPU/memory thresholds.
This is the industry-standard Kubernetes autoscaling approach.
"""

import logging
import os
import subprocess
import tempfile
from typing import Dict

logger = logging.getLogger(__name__)


class HPABaseline:
    """Kubernetes HPA-based autoscaling."""

    def __init__(self, namespace: str, kubectl: str = "microk8s kubectl"):
        self.namespace = namespace
        self.kubectl = kubectl

    def setup(self, services: Dict, config: Dict):
        """
        Apply HPA to all scalable services.

        Args:
            services: Services dict from app_config.yaml
            config: Approach config with HPA parameters
        """
        cpu_target = config.get("cpu_target_utilization", 70)
        memory_target = config.get("memory_target_utilization", 80)
        min_replicas = config.get("min_replicas", 1)
        max_replicas = config.get("max_replicas", 5)
        scale_down_stab = config.get("scale_down_stabilization_seconds", 60)

        logger.info(
            f"[HPA] Setting up: CPU={cpu_target}%, MEM={memory_target}%, "
            f"replicas={min_replicas}-{max_replicas}"
        )

        # First remove any existing HPA
        self._run(f"delete hpa --all -n {self.namespace} --ignore-not-found=true")

        # Reset all to 1 replica first
        for svc_name, svc_config in services.items():
            if svc_config.get("scalable", False):
                self._run(
                    f"scale deployment {svc_name} --replicas=1 -n {self.namespace}"
                )

        for svc_name, svc_config in services.items():
            if not svc_config.get("scalable", False):
                continue

            hpa_yaml = f"""apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {svc_name}-hpa
  namespace: {self.namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: {svc_name}
  minReplicas: {min_replicas}
  maxReplicas: {max_replicas}
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: {cpu_target}
  behavior:
    scaleDown:
      stabilizationWindowSeconds: {scale_down_stab}
    scaleUp:
      stabilizationWindowSeconds: 0
"""
            self._apply_yaml(hpa_yaml)
            logger.info(f"  {svc_name} → HPA applied")

    def teardown(self, services: Dict):
        """Remove all HPA and reset replicas."""
        logger.info("[HPA] Teardown — removing all HPA")
        self._run(f"delete hpa --all -n {self.namespace} --ignore-not-found=true")
        for svc_name, svc_config in services.items():
            if svc_config.get("scalable", False):
                self._run(
                    f"scale deployment {svc_name} --replicas=1 -n {self.namespace}"
                )

    def _apply_yaml(self, yaml_content: str) -> bool:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            f.write(yaml_content)
            tmp = f.name
        try:
            return self._run(f"apply -f {tmp}")
        finally:
            os.unlink(tmp)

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
