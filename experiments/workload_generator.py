"""
Workload Generator

Generates HTTP load against the target application using `hey`.
Reads workload parameters from experiment_matrix.yaml.
Runs as a subprocess so it can be started/stopped independently.
"""

import logging
import subprocess
import time
import threading
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class WorkloadGenerator:
    """
    Generates configurable HTTP workloads using hey.

    Supports ramp-up and sustained load phases.
    """

    def __init__(self, target_url: str):
        """
        Args:
            target_url: Base URL to hit (e.g., http://boutique.local)
        """
        self.target_url = target_url.rstrip("/")
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, workload_config: Dict):
        """
        Start generating load in background.

        Args:
            workload_config: Workload definition from experiment_matrix.yaml
                Expected keys: duration_minutes, concurrent_users, requests_per_second, ramp_up_seconds
        """
        duration_sec = workload_config.get("duration_minutes", 10) * 60
        concurrent = workload_config.get("concurrent_users", 100)
        rps = workload_config.get("requests_per_second", 50)
        ramp_up = workload_config.get("ramp_up_seconds", 30)

        logger.info(
            f"[WORKLOAD] Starting: duration={duration_sec}s, "
            f"concurrent={concurrent}, rps={rps}, ramp_up={ramp_up}s"
        )

        self._thread = threading.Thread(
            target=self._run_workload,
            args=(duration_sec, concurrent, rps, ramp_up),
            daemon=True,
        )
        self._thread.start()

    def _run_workload(
        self, duration_sec: int, concurrent: int, rps: int, ramp_up: int
    ):
        """Execute the workload with ramp-up phase."""
        url = f"{self.target_url}/"

        # Phase 1: Ramp-up (gradually increase load)
        if ramp_up > 0:
            ramp_steps = 5
            step_duration = ramp_up // ramp_steps
            for i in range(1, ramp_steps + 1):
                if not self._is_running():
                    return
                step_concurrent = max(1, (concurrent * i) // ramp_steps)
                step_rps = max(1, (rps * i) // ramp_steps)
                logger.info(
                    f"  [RAMP] Step {i}/{ramp_steps}: "
                    f"c={step_concurrent}, rps={step_rps}"
                )
                cmd = [
                    "hey",
                    "-z", f"{step_duration}s",
                    "-c", str(step_concurrent),
                    "-q", str(max(1, step_rps // max(step_concurrent, 1))),
                    "-t", "10",
                    url,
                ]
                try:
                    subprocess.run(
                        cmd, capture_output=True, text=True,
                        timeout=step_duration + 30
                    )
                except subprocess.TimeoutExpired:
                    pass

        # Phase 2: Sustained load
        sustained_duration = duration_sec - ramp_up
        if sustained_duration > 0:
            logger.info(
                f"  [SUSTAINED] c={concurrent}, rps={rps}, "
                f"duration={sustained_duration}s"
            )
            cmd = [
                "hey",
                "-z", f"{sustained_duration}s",
                "-c", str(concurrent),
                "-q", str(max(1, rps // max(concurrent, 1))),
                "-t", "10",
                url,
            ]
            try:
                self._process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                self._process.wait(timeout=sustained_duration + 60)
            except subprocess.TimeoutExpired:
                self.stop()
            except Exception as e:
                logger.error(f"Workload error: {e}")
            finally:
                self._process = None

        logger.info("[WORKLOAD] Completed")

    def stop(self):
        """Stop the workload generator."""
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        logger.info("[WORKLOAD] Stopped")

    def wait(self, timeout: Optional[int] = None):
        """Wait for the workload to finish."""
        if self._thread:
            self._thread.join(timeout=timeout)

    def _is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @staticmethod
    def quick_test(target_url: str) -> bool:
        """Quick connectivity test — send 5 requests."""
        try:
            result = subprocess.run(
                ["hey", "-n", "5", "-c", "1", target_url],
                capture_output=True, text=True, timeout=30,
            )
            if "200" in result.stdout:
                logger.info(f"[WORKLOAD] Quick test passed: {target_url}")
                return True
            else:
                logger.error(f"[WORKLOAD] Quick test failed: {result.stdout[:200]}")
                return False
        except Exception as e:
            logger.error(f"[WORKLOAD] Quick test error: {e}")
            return False
