"""
Action Space — Definition 2 from the paper.

A = {Split, Merge, Reconfigure_coupling, Adjust_cohesion}

Each action targets a specific design principle for adjustment at runtime.
This module defines the abstract actions and maps them to concrete
Kubernetes operations (Decision 1 — Option A).

Mapping:
    Split              → Scale out (increase replicas)
    Merge              → Scale in (decrease replicas)
    Reconfigure_coupling → Adjust resource limits
    Adjust_cohesion    → Modify traffic routing via Istio
"""

import logging
import subprocess
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class Action(IntEnum):
    """
    Discrete action space — indices used by DQN.

    Order matters: the DQN output layer has 4 neurons, one per action.
    """
    SPLIT = 0                     # Scale out
    MERGE = 1                     # Scale in
    RECONFIGURE_COUPLING = 2      # Adjust resource limits
    ADJUST_COHESION = 3           # Modify traffic routing

    @staticmethod
    def size() -> int:
        """Action space dimensionality — must be 4 per Definition 2."""
        return 4

    @staticmethod
    def names() -> list:
        """Return ordered list of action names."""
        return ["Split", "Merge", "Reconfigure_coupling", "Adjust_cohesion"]

    @staticmethod
    def from_index(index: int) -> "Action":
        """Convert DQN output index to Action enum."""
        return Action(index)


@dataclass
class ActionResult:
    """Result of executing an action."""
    success: bool
    action: Action
    service: str
    details: str                  # Human-readable description of what happened
    from_state: Dict              # State before action (for logging)
    to_state: Optional[Dict]      # State after action (filled after observation)


class ActionExecutor:
    """
    Executes abstract AMOF actions as concrete Kubernetes operations.

    Reads action parameters from framework_config.yaml.
    All K8s operations go through kubectl — no direct API calls.
    """

    def __init__(self, config: Dict, namespace: str, kubectl_prefix: str = "kubectl"):
        """
        Args:
            config: Action configuration from framework_config.yaml['actions']
            namespace: Kubernetes namespace for the target app
            kubectl_prefix: kubectl command (e.g., "microk8s kubectl" or "kubectl")
        """
        self.config = config
        self.namespace = namespace
        self.kubectl = kubectl_prefix

        # Scaling constraints from framework config
        self.min_replicas = config.get("min_replicas", 1)
        self.max_replicas = config.get("max_replicas", 10)

        # Track current replicas per service (updated after each action)
        self._current_replicas: Dict[str, int] = {}

        # Cooldown tracking: {service: last_action_timestamp}
        self._last_action_time: Dict[str, float] = {}
        self.cooldown_seconds = config.get("cooldown_seconds", 60)

    def execute(self, action: Action, service: str, current_replicas: int) -> ActionResult:
        """
        Execute an action on a service.

        Args:
            action: The Action to execute
            service: Target service name
            current_replicas: Current replica count for the service

        Returns:
            ActionResult with success status and details
        """
        logger.info(f"Executing {action.name} on {service} (current replicas: {current_replicas})")

        if action == Action.SPLIT:
            return self._execute_split(service, current_replicas)
        elif action == Action.MERGE:
            return self._execute_merge(service, current_replicas)
        elif action == Action.RECONFIGURE_COUPLING:
            return self._execute_reconfigure_coupling(service)
        elif action == Action.ADJUST_COHESION:
            return self._execute_adjust_cohesion(service)
        else:
            return ActionResult(
                success=False, action=action, service=service,
                details=f"Unknown action: {action}", from_state={}, to_state=None
            )

    def _execute_split(self, service: str, current_replicas: int) -> ActionResult:
        """
        Split → Scale out: increase replica count by 1.

        Respects max_replicas constraint.
        """
        new_replicas = min(current_replicas + 1, self.max_replicas)

        if new_replicas == current_replicas:
            return ActionResult(
                success=True, action=Action.SPLIT, service=service,
                details=f"Already at max replicas ({self.max_replicas}), no change",
                from_state={"replicas": current_replicas}, to_state=None
            )

        success = self._scale_deployment(service, new_replicas)
        return ActionResult(
            success=success, action=Action.SPLIT, service=service,
            details=f"Scaled {service}: {current_replicas} → {new_replicas} replicas",
            from_state={"replicas": current_replicas}, to_state=None
        )

    def _execute_merge(self, service: str, current_replicas: int) -> ActionResult:
        """
        Merge → Scale in: decrease replica count by 1.

        Respects min_replicas constraint.
        """
        new_replicas = max(current_replicas - 1, self.min_replicas)

        if new_replicas == current_replicas:
            return ActionResult(
                success=True, action=Action.MERGE, service=service,
                details=f"Already at min replicas ({self.min_replicas}), no change",
                from_state={"replicas": current_replicas}, to_state=None
            )

        success = self._scale_deployment(service, new_replicas)
        return ActionResult(
            success=success, action=Action.MERGE, service=service,
            details=f"Scaled {service}: {current_replicas} → {new_replicas} replicas",
            from_state={"replicas": current_replicas}, to_state=None
        )

    def _execute_reconfigure_coupling(self, service: str) -> ActionResult:
        """
        Reconfigure_coupling → Adjust resource limits.

        Increases CPU/memory limits to reduce inter-service pressure.
        Uses kubectl set resources which doesn't require knowing the container name.
        """
        cpu_limit = self.config.get("reconfigure_coupling", {}).get("cpu_limit", "200m")
        mem_limit = self.config.get("reconfigure_coupling", {}).get("memory_limit", "256Mi")
        cpu_request = self.config.get("reconfigure_coupling", {}).get("cpu_request", "100m")
        mem_request = self.config.get("reconfigure_coupling", {}).get("memory_request", "128Mi")

        # Get the actual container name from the deployment
        container_name = self._get_container_name(service)
        if not container_name:
            return ActionResult(
                success=False, action=Action.RECONFIGURE_COUPLING, service=service,
                details=f"Could not determine container name for {service}",
                from_state={}, to_state=None
            )

        success = self._kubectl_run(
            f"set resources deployment {service} -n {self.namespace} "
            f"-c {container_name} "
            f"--limits=cpu={cpu_limit},memory={mem_limit} "
            f"--requests=cpu={cpu_request},memory={mem_request}"
        )

        return ActionResult(
            success=success, action=Action.RECONFIGURE_COUPLING, service=service,
            details=f"Set resources for {service}/{container_name}: "
                    f"limits={cpu_limit}/{mem_limit}, requests={cpu_request}/{mem_request}",
            from_state={}, to_state=None
        )

    def _get_container_name(self, service: str) -> Optional[str]:
        """Get the main (non-istio-proxy) container name from a deployment."""
        full_cmd = (
            f"{self.kubectl} get deployment {service} -n {self.namespace} "
            f"-o jsonpath='{{.spec.template.spec.containers[*].name}}'"
        )
        try:
            result = subprocess.run(
                full_cmd, shell=True, capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                containers = result.stdout.strip().split()
                # Return first non-istio-proxy container
                for c in containers:
                    if c != "istio-proxy":
                        return c
                return containers[0]
        except Exception as e:
            logger.error(f"Failed to get container name for {service}: {e}")
        return None

    def _execute_adjust_cohesion(self, service: str) -> ActionResult:
        """
        Adjust_cohesion → Modify traffic routing via Istio.

        Shifts traffic weight toward healthier instances to improve
        effective cohesion (less forwarding to degraded instances).
        """
        weight_shift = self.config.get("adjust_cohesion", {}).get("weight_shift_percent", 20)

        # Apply Istio VirtualService traffic shifting
        # This is a simplified version — production would use Istio API
        vs_yaml = f"""
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: {service}-cohesion-route
  namespace: {self.namespace}
spec:
  hosts:
  - {service}
  http:
  - route:
    - destination:
        host: {service}
      weight: {100 - weight_shift}
    retries:
      attempts: 2
      perTryTimeout: 2s
"""

        # Write temp file and apply
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(vs_yaml)
            temp_path = f.name

        success = self._kubectl_run(f"apply -f {temp_path}")
        os.unlink(temp_path)

        return ActionResult(
            success=success, action=Action.ADJUST_COHESION, service=service,
            details=f"Adjusted traffic routing for {service}: weight shift {weight_shift}%",
            from_state={}, to_state=None
        )

    def _scale_deployment(self, service: str, replicas: int) -> bool:
        """Scale a Kubernetes deployment to the target replica count."""
        return self._kubectl_run(
            f"scale deployment {service} --replicas={replicas} -n {self.namespace}"
        )

    def _kubectl_run(self, command: str) -> bool:
        """
        Run a kubectl command.

        Returns True if successful, False otherwise.
        """
        full_cmd = f"{self.kubectl} {command}"
        logger.debug(f"Running: {full_cmd}")

        try:
            result = subprocess.run(
                full_cmd, shell=True, capture_output=True, text=True, timeout=30
            )
            if result.returncode == 0:
                logger.debug(f"Success: {result.stdout.strip()}")
                return True
            else:
                logger.error(f"kubectl failed: {result.stderr.strip()}")
                return False
        except subprocess.TimeoutExpired:
            logger.error(f"kubectl command timed out: {full_cmd}")
            return False
        except Exception as e:
            logger.error(f"kubectl error: {e}")
            return False

    def get_current_replicas(self, service: str) -> int:
        """Query Kubernetes for current replica count of a service."""
        full_cmd = (
            f"{self.kubectl} get deployment {service} -n {self.namespace} "
            f"-o jsonpath='{{.spec.replicas}}'"
        )
        try:
            result = subprocess.run(
                full_cmd, shell=True, capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                return int(result.stdout.strip())
        except Exception as e:
            logger.error(f"Failed to get replicas for {service}: {e}")

        return 1  # Safe default
