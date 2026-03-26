"""
Design Metrics — Coupling, Cohesion, Granularity

Computes the three design principle metrics from:
- Coupling: Istio inter-service call rates
- Cohesion: Internal processing vs external forwarding ratio
- Granularity: Dependency graph structure

All values are normalized to [0, 1] per paper Table 3:
    Coupling:    Loose (0.1-0.2), Medium (0.3-0.5), Tight (0.6-1.0)
    Cohesion:    Low (0.1-0.3), Medium (0.4-0.6), High (0.7-1.0)
    Granularity: Low (0.1-0.2), Medium (0.3-0.5), High (0.6-1.0)

CRITICAL: These must produce NON-ZERO values at EVERY collection interval.
If live data is unavailable, the last known value is used — never 0.0.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import requests
import numpy as np

logger = logging.getLogger(__name__)


class DesignMetricsCalculator:
    """
    Computes coupling, cohesion, and granularity for each service.

    Uses the dependency graph from app_config.yaml and live Istio
    traffic data from Prometheus.
    """

    def __init__(
        self,
        prometheus_url: str,
        namespace: str,
        services_config: Dict,
        timeout: int = 5,
    ):
        """
        Args:
            prometheus_url: Prometheus base URL
            namespace: Kubernetes namespace
            services_config: The 'services' section from app_config.yaml
            timeout: HTTP timeout
        """
        self.base_url = prometheus_url.rstrip("/")
        self.query_url = f"{self.base_url}/api/v1/query"
        self.namespace = namespace
        self.services = services_config
        self.timeout = timeout

        # Build the static dependency graph
        self.dependency_graph = self._build_dependency_graph()
        self.total_services = len(self.services)

        # Cache for last known values — NEVER return 0.0
        self._last_coupling: Dict[str, float] = {}
        self._last_cohesion: Dict[str, float] = {}
        self._last_granularity: Dict[str, float] = {}

        # Pre-compute static granularity (it only changes if pod topology changes)
        self._static_granularity = self._compute_static_granularity()

        logger.info(
            f"DesignMetricsCalculator initialized: "
            f"{self.total_services} services, "
            f"dependency edges: {sum(len(v) for v in self.dependency_graph.values())}"
        )

    def _build_dependency_graph(self) -> Dict[str, List[str]]:
        """Build adjacency list from app_config services."""
        graph = {}
        for svc_name, svc_config in self.services.items():
            deps = svc_config.get("dependencies", [])
            graph[svc_name] = deps
        return graph

    # -----------------------------------------------------------------------
    # COUPLING — from Istio inter-service call rates
    # -----------------------------------------------------------------------

    def compute_coupling(self, interval: str = "1m") -> Dict[str, float]:
        """
        Compute coupling score for each service.

        Coupling = normalized inter-service call rate.
        Higher outgoing calls/sec to other services = tighter coupling.

        Returns: {service_name: coupling_score} where score ∈ [0, 1]
        """
        # Query: outgoing request rate per source service
        query = (
            f'sum(rate(istio_requests_total{{'
            f'reporter="source",'
            f'source_workload_namespace="{self.namespace}"'
            f'}}[{interval}])) by (source_workload)'
        )
        raw_rates = self._query_prometheus(query, label_key="source_workload")

        if not raw_rates:
            # Fallback: try without reporter filter
            query = (
                f'sum(rate(istio_requests_total{{'
                f'destination_workload_namespace="{self.namespace}"'
                f'}}[{interval}])) by (destination_workload)'
            )
            raw_rates = self._query_prometheus(query, label_key="destination_workload")

        if not raw_rates:
            if not hasattr(self, '_last_coupling_warn') or \
               (time.time() - self._last_coupling_warn > 60):
                logger.warning("No coupling data from Istio, using cached/default values")
                self._last_coupling_warn = time.time()
            return self._get_cached_or_default(self._last_coupling, "coupling")

        # Normalize: min-max across all services
        all_values = list(raw_rates.values())
        normalized = self._min_max_normalize(raw_rates, all_values)

        # Update cache and ensure all services have values
        result = {}
        for svc in self.services:
            if svc in normalized and normalized[svc] > 0.0:
                result[svc] = normalized[svc]
                self._last_coupling[svc] = normalized[svc]
            elif svc in self._last_coupling:
                result[svc] = self._last_coupling[svc]
            else:
                # First time, no data — use dependency count as proxy
                dep_count = len(self.dependency_graph.get(svc, []))
                result[svc] = min(dep_count / max(self.total_services, 1), 1.0)
                result[svc] = max(result[svc], 0.05)  # Never zero
                self._last_coupling[svc] = result[svc]

        return result

    # -----------------------------------------------------------------------
    # COHESION — internal processing vs external forwarding
    # -----------------------------------------------------------------------

    def compute_cohesion(self, interval: str = "1m") -> Dict[str, float]:
        """
        Compute cohesion score for each service.

        Cohesion = ratio of internal request processing time to total time.
        A service that processes requests internally (high duration, low forwarding)
        has high cohesion. A service that mostly forwards has low cohesion.

        Returns: {service_name: cohesion_score} where score ∈ [0, 1]
        """
        # Internal processing: request duration at destination
        internal_query = (
            f'sum(rate(istio_request_duration_milliseconds_sum{{'
            f'reporter="destination",'
            f'destination_workload_namespace="{self.namespace}"'
            f'}}[{interval}])) by (destination_workload)'
        )
        internal = self._query_prometheus(internal_query, label_key="destination_workload")

        # External forwarding: outgoing request count from source
        external_query = (
            f'sum(rate(istio_requests_total{{'
            f'reporter="source",'
            f'source_workload_namespace="{self.namespace}"'
            f'}}[{interval}])) by (source_workload)'
        )
        external = self._query_prometheus(external_query, label_key="source_workload")

        if not internal and not external:
            if not hasattr(self, '_last_cohesion_warn') or \
               (time.time() - self._last_cohesion_warn > 60):
                logger.warning("No cohesion data from Istio, using cached/default values")
                self._last_cohesion_warn = time.time()
            return self._get_cached_or_default(self._last_cohesion, "cohesion")

        # Cohesion = internal / (internal + external), normalized
        result = {}
        for svc in self.services:
            int_val = internal.get(svc, 0.0)
            ext_val = external.get(svc, 0.0)
            total = int_val + ext_val

            if total > 0:
                raw_cohesion = int_val / total
            elif svc in self._last_cohesion:
                raw_cohesion = self._last_cohesion[svc]
            else:
                # No dependencies = high cohesion (self-contained)
                dep_count = len(self.dependency_graph.get(svc, []))
                raw_cohesion = 1.0 - min(dep_count / max(self.total_services, 1), 0.9)

            # Clamp to [0.05, 1.0] — never zero
            raw_cohesion = max(min(raw_cohesion, 1.0), 0.05)
            result[svc] = raw_cohesion
            self._last_cohesion[svc] = raw_cohesion

        return result

    # -----------------------------------------------------------------------
    # GRANULARITY — from dependency graph
    # -----------------------------------------------------------------------

    def compute_granularity(self, pod_counts: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """
        Compute granularity score for each service.

        Granularity = f(dependency_count, total_services, pod_count).

        Base granularity is static (from dependency graph). If pod_counts
        are provided, dynamic adjustment accounts for replica scaling.

        Returns: {service_name: granularity_score} where score ∈ [0, 1]
        """
        result = {}
        for svc in self.services:
            base = self._static_granularity.get(svc, 0.3)

            # Dynamic adjustment: more replicas = finer granularity
            if pod_counts and svc in pod_counts:
                pods = pod_counts[svc]
                # Slight boost for scaled-out services (more instances = finer grain)
                pod_factor = min(pods / 5.0, 1.0) * 0.2  # Max 20% boost
                adjusted = min(base + pod_factor, 1.0)
            else:
                adjusted = base

            # Never zero
            adjusted = max(adjusted, 0.05)
            result[svc] = adjusted
            self._last_granularity[svc] = adjusted

        return result

    def _compute_static_granularity(self) -> Dict[str, float]:
        """
        Compute base granularity from the static dependency graph.

        Services with fewer dependencies relative to total = finer granularity.
        A standalone service (0 deps) has high granularity (well-decomposed).
        A service with many deps (like frontend) has lower granularity.
        """
        result = {}
        max_deps = max(
            len(deps) for deps in self.dependency_graph.values()
        ) if self.dependency_graph else 1

        for svc, deps in self.dependency_graph.items():
            dep_count = len(deps)
            # Inverse relationship: fewer deps = higher granularity
            # Normalized so 0 deps → ~0.9, max deps → ~0.1
            if max_deps > 0:
                raw = 1.0 - (dep_count / max_deps) * 0.8
            else:
                raw = 0.5
            result[svc] = max(min(raw, 1.0), 0.1)

        return result

    # -----------------------------------------------------------------------
    # Combined collection
    # -----------------------------------------------------------------------

    def collect_all(
        self,
        interval: str = "1m",
        pod_counts: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Collect all design metrics for all services.

        Returns: {
            service_name: {
                "coupling": float,
                "cohesion": float,
                "granularity": float
            }
        }

        GUARANTEE: No value will ever be 0.0.
        """
        coupling = self.compute_coupling(interval)
        cohesion = self.compute_cohesion(interval)
        granularity = self.compute_granularity(pod_counts)

        result = {}
        for svc in self.services:
            result[svc] = {
                "coupling": coupling.get(svc, 0.05),
                "cohesion": cohesion.get(svc, 0.05),
                "granularity": granularity.get(svc, 0.05),
            }

        return result

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _query_prometheus(self, promql: str, label_key: str) -> Dict[str, float]:
        """Execute PromQL via POST and return {label_value: float_value}."""
        try:
            resp = requests.post(
                self.query_url,
                data={"query": promql},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") != "success":
                return {}

            results = {}
            for item in data.get("data", {}).get("result", []):
                label = item.get("metric", {}).get(label_key, "unknown")
                value = float(item.get("value", [0, 0])[1])
                results[label] = value
            return results

        except Exception as e:
            logger.debug(f"Prometheus query failed: {e}")
            return {}

    def _min_max_normalize(
        self, data: Dict[str, float], all_values: List[float]
    ) -> Dict[str, float]:
        """Min-max normalize values to [0.05, 1.0]."""
        if not all_values:
            return data

        min_val = min(all_values)
        max_val = max(all_values)
        range_val = max_val - min_val

        if range_val == 0:
            return {k: 0.5 for k in data}

        return {
            k: max((v - min_val) / range_val, 0.05)
            for k, v in data.items()
        }

    def _get_cached_or_default(
        self, cache: Dict[str, float], metric_name: str
    ) -> Dict[str, float]:
        """Return cached values or sensible defaults. Never return 0.0."""
        result = {}
        for svc in self.services:
            if svc in cache:
                result[svc] = cache[svc]
            else:
                # Sensible default based on dependency graph
                dep_count = len(self.dependency_graph.get(svc, []))
                if metric_name == "coupling":
                    result[svc] = min(dep_count / max(self.total_services, 1), 1.0)
                elif metric_name == "cohesion":
                    result[svc] = 1.0 - min(dep_count / max(self.total_services, 1), 0.9)
                else:
                    result[svc] = 0.3
                result[svc] = max(result[svc], 0.05)
        return result
