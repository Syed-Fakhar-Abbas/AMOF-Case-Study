"""
RFC Labeler — Ground Truth Generation

Creates the 'degraded' label for RFC training data.

A sample is labeled degraded=True if ANY of these conditions is met:
    - CPU usage > 80% (τ_cpu = 0.80)
    - Memory usage > 85% (τ_mem = 0.85)
    - P95 latency > 500ms (τ_lat = 500.0)
    - Error rate > 5% (τ_err = 0.05)

Thresholds are read from framework_config.yaml — not hardcoded.
This labeling logic is documented here for reproducibility and
peer review transparency.
"""

import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


class DegradationLabeler:
    """
    Labels metric data with degraded=True/False for RFC training.

    This is a critical component — the quality of RFC depends entirely
    on the quality of these labels. Any change to labeling logic must be
    documented and the RFC retrained.
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: The 'rfc.degradation_thresholds' section from framework_config.yaml
        """
        self.tau_cpu = config.get("cpu_usage", 0.80)
        self.tau_memory = config.get("memory_usage", 0.85)
        self.tau_latency_ms = config.get("latency_p95_ms", 500.0)
        self.tau_error_rate = config.get("error_rate", 0.05)

        logger.info(
            f"DegradationLabeler initialized: "
            f"τ_cpu={self.tau_cpu}, τ_mem={self.tau_memory}, "
            f"τ_lat={self.tau_latency_ms}ms, τ_err={self.tau_error_rate}"
        )

    def label_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add 'degraded' column to a DataFrame of collected metrics.

        Expected columns (normalized values):
            - cpu: CPU utilization [0, 1]
            - memory: Memory utilization [0, 1]
            - raw_latency_ms: P95 latency in milliseconds
            - error_rate: Error rate [0, 1] (optional, defaults to 0)

        Returns: DataFrame with added 'degraded' column (bool)
        """
        df = df.copy()

        # Apply labeling rules — degraded if ANY condition is True
        conditions = pd.Series(False, index=df.index)

        if "cpu" in df.columns:
            cpu_degraded = df["cpu"] > self.tau_cpu
            conditions = conditions | cpu_degraded
            count = cpu_degraded.sum()
            if count > 0:
                logger.debug(f"  CPU degradation: {count} samples (>{self.tau_cpu})")

        if "memory" in df.columns:
            mem_degraded = df["memory"] > self.tau_memory
            conditions = conditions | mem_degraded
            count = mem_degraded.sum()
            if count > 0:
                logger.debug(f"  Memory degradation: {count} samples (>{self.tau_memory})")

        if "raw_latency_ms" in df.columns:
            lat_degraded = df["raw_latency_ms"] > self.tau_latency_ms
            conditions = conditions | lat_degraded
            count = lat_degraded.sum()
            if count > 0:
                logger.debug(f"  Latency degradation: {count} samples (>{self.tau_latency_ms}ms)")

        if "error_rate" in df.columns:
            err_degraded = df["error_rate"] > self.tau_error_rate
            conditions = conditions | err_degraded
            count = err_degraded.sum()
            if count > 0:
                logger.debug(f"  Error rate degradation: {count} samples (>{self.tau_error_rate})")

        df["degraded"] = conditions.astype(int)

        # Log summary
        total = len(df)
        degraded = df["degraded"].sum()
        logger.info(
            f"Labeling complete: {degraded}/{total} samples degraded "
            f"({degraded/total*100:.1f}%)"
        )

        if degraded == 0:
            logger.warning(
                "No degraded samples found! RFC needs both classes. "
                "Consider collecting data under stress workloads."
            )

        if degraded == total:
            logger.warning(
                "All samples labeled as degraded! RFC needs both classes. "
                "Consider collecting data under normal workloads."
            )

        return df

    def label_single(
        self,
        cpu: float,
        memory: float,
        latency_ms: float,
        error_rate: float = 0.0,
    ) -> bool:
        """
        Label a single observation.

        Returns True if degraded, False if normal.
        """
        return (
            cpu > self.tau_cpu
            or memory > self.tau_memory
            or latency_ms > self.tau_latency_ms
            or error_rate > self.tau_error_rate
        )

    def get_thresholds(self) -> Dict:
        """Return current thresholds for documentation/logging."""
        return {
            "cpu_usage": self.tau_cpu,
            "memory_usage": self.tau_memory,
            "latency_p95_ms": self.tau_latency_ms,
            "error_rate": self.tau_error_rate,
            "rule": "degraded = True if ANY threshold exceeded",
        }
