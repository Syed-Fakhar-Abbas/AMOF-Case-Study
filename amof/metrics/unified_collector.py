"""
Unified Metric Collector

Merges Prometheus runtime metrics and design metrics into a single
State object per service per collection interval. This is the bridge
between raw monitoring data and the AMOF state space.
"""

import csv
import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, List, Optional

from ..state import State, StateNormalizer
from .prometheus_collector import PrometheusCollector
from .design_metrics import DesignMetricsCalculator

logger = logging.getLogger(__name__)


class UnifiedCollector:
    """
    Collects all metrics and produces State objects.

    Usage:
        collector = UnifiedCollector(framework_config, app_config)
        states = collector.collect()  # → {service: State}
    """

    def __init__(self, framework_config: Dict, app_config: Dict):
        """
        Args:
            framework_config: Parsed framework_config.yaml
            app_config: Parsed app_config.yaml for the target application
        """
        monitoring = framework_config.get("monitoring", {})
        prometheus_url = monitoring.get("prometheus_url", "http://localhost:9090")
        namespace = app_config.get("app", {}).get("namespace", "default")
        timeout = monitoring.get("scrape_timeout_seconds", 5)
        self.interval = monitoring.get("collection_interval_seconds", 10)

        # Service list (only scalable services)
        self.services_config = app_config.get("services", {})
        self.service_names = list(self.services_config.keys())

        # Initialize sub-collectors
        self.prometheus = PrometheusCollector(
            prometheus_url=prometheus_url,
            namespace=namespace,
            timeout=timeout,
        )
        self.design_metrics = DesignMetricsCalculator(
            prometheus_url=prometheus_url,
            namespace=namespace,
            services_config=self.services_config,
            timeout=timeout,
        )

        # State normalizer
        normalizer_config = framework_config.get("normalization", {})
        self.normalizer = StateNormalizer(normalizer_config)

        # Logging configuration
        log_config = framework_config.get("logging", {})
        self.log_metrics = log_config.get("log_metrics", True)
        self.log_dir = log_config.get("log_dir", "logs")

        # CSV writer for metric logging
        self._csv_writer = None
        self._csv_file = None

        logger.info(
            f"UnifiedCollector initialized: {len(self.service_names)} services, "
            f"interval={self.interval}s"
        )

    def collect(self) -> Dict[str, State]:
        """
        Collect all metrics for all services and return State objects.

        Returns: {service_name: State}
        """
        timestamp = datetime.utcnow().isoformat()
        interval_str = f"{max(self.interval * 2, 120)}s"  # Look back 2x interval for rate calculations

        # Collect runtime metrics from Prometheus
        runtime_metrics = self.prometheus.collect_all(
            services=self.service_names,
            interval=interval_str,
        )

        # Collect pod counts (needed for dynamic granularity)
        pod_counts = self.prometheus.collect_pod_count(self.service_names)

        # Collect design metrics
        design = self.design_metrics.collect_all(
            interval=interval_str,
            pod_counts=pod_counts,
        )

        # Build State objects
        states = {}
        for svc in self.service_names:
            rt = runtime_metrics.get(svc, {})
            dm = design.get(svc, {})

            try:
                state = self.normalizer.build_state(
                    raw_cpu=rt.get("cpu", 0.0),
                    raw_memory_bytes=rt.get("memory_bytes", 0.0),
                    raw_latency_ms=rt.get("latency_ms", 0.0),
                    coupling=dm.get("coupling", 0.05),
                    cohesion=dm.get("cohesion", 0.05),
                    granularity=dm.get("granularity", 0.05),
                    timestamp=timestamp,
                    service=svc,
                )
                states[svc] = state
            except ValueError as e:
                # Skip this service for this interval — don't crash the whole collection
                logger.debug(f"Skipping {svc} this interval: {e}")

        # Log to CSV if enabled
        if self.log_metrics:
            self._log_states(states)

        return states

    def collect_continuous(
        self,
        duration_seconds: int,
        output_path: str,
        experiment_name: str = "",
    ) -> str:
        """
        Collect metrics continuously for a duration and save to CSV.

        Args:
            duration_seconds: How long to collect
            output_path: Path to output CSV file
            experiment_name: Experiment identifier for the CSV

        Returns: Path to the output CSV file
        """
        logger.info(
            f"Starting continuous collection: {duration_seconds}s, "
            f"interval={self.interval}s, output={output_path}"
        )

        # Prepare CSV
        fieldnames = [
            "timestamp", "experiment", "service",
            "cpu", "memory", "latency", "coupling", "cohesion", "granularity",
            "raw_cpu", "raw_memory_bytes", "raw_latency_ms",
            "raw_coupling", "raw_cohesion", "raw_granularity",
        ]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        samples_collected = 0

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            start_time = time.time()
            while (time.time() - start_time) < duration_seconds:
                try:
                    states = self.collect()

                    for svc, state in states.items():
                        row = {
                            "timestamp": state.timestamp,
                            "experiment": experiment_name,
                            "service": svc,
                            "cpu": state.cpu,
                            "memory": state.memory,
                            "latency": state.latency,
                            "coupling": state.coupling,
                            "cohesion": state.cohesion,
                            "granularity": state.granularity,
                            "raw_cpu": state.raw_cpu,
                            "raw_memory_bytes": state.raw_memory,
                            "raw_latency_ms": state.raw_latency_ms,
                            "raw_coupling": state.raw_coupling,
                            "raw_cohesion": state.raw_cohesion,
                            "raw_granularity": state.raw_granularity,
                        }
                        writer.writerow(row)
                        samples_collected += 1

                    # Flush periodically
                    f.flush()

                except Exception as e:
                    logger.error(f"Collection error: {e}")

                # Wait for next interval
                elapsed = time.time() - start_time
                next_tick = ((elapsed // self.interval) + 1) * self.interval
                sleep_time = max(0, next_tick - (time.time() - start_time))
                time.sleep(sleep_time)

        logger.info(f"Collection complete: {samples_collected} samples → {output_path}")
        return output_path

    def _log_states(self, states: Dict[str, State]):
        """Log states to the metrics log file."""
        if not self._csv_writer:
            os.makedirs(self.log_dir, exist_ok=True)
            log_path = os.path.join(
                self.log_dir, f"metrics_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
            )
            self._csv_file = open(log_path, "w", newline="")
            fieldnames = list(next(iter(states.values())).to_dict().keys())
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames)
            self._csv_writer.writeheader()

        for state in states.values():
            self._csv_writer.writerow(state.to_dict())
        self._csv_file.flush()

    def close(self):
        """Clean up resources."""
        if self._csv_file:
            self._csv_file.close()
