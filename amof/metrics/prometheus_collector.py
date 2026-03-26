"""
Prometheus Metric Collector

Collects runtime metrics (CPU, memory, latency) from Prometheus.
Queries are parameterized by namespace and service list from app_config.yaml.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)


class PrometheusCollector:
    """
    Collects CPU, memory, and latency metrics from Prometheus.

    All queries are parameterized — no hardcoded service names or namespaces.
    """

    def __init__(self, prometheus_url: str, namespace: str, timeout: int = 5):
        """
        Args:
            prometheus_url: Prometheus base URL (e.g., http://localhost:9090)
            namespace: Kubernetes namespace to query
            timeout: HTTP request timeout in seconds
        """
        self.base_url = prometheus_url.rstrip("/")
        self.query_url = f"{self.base_url}/api/v1/query"
        self.namespace = namespace
        self.timeout = timeout

        # Verify Prometheus is reachable
        self._verify_connection()

    def _verify_connection(self):
        """Check that Prometheus is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/-/healthy", timeout=self.timeout)
            if resp.status_code == 200:
                logger.info(f"Prometheus connected at {self.base_url}")
            else:
                logger.warning(f"Prometheus health check returned {resp.status_code}")
        except requests.ConnectionError:
            logger.error(f"Cannot reach Prometheus at {self.base_url}")
            raise

    def _query(self, promql: str, label_key: str = None) -> Dict:
        """
        Execute a PromQL query and return parsed results.

        Uses POST with form-encoded body to avoid shell/URL quoting issues
        with PromQL label matchers like {namespace="gob"}.

        Args:
            promql: PromQL query string
            label_key: Metric label to use as dict key. If None, tries
                       common labels (destination_workload, pod, container).

        Returns dict mapping service_name → float value.
        """
        try:
            resp = requests.post(
                self.query_url,
                data={"query": promql},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") != "success":
                logger.error(f"Prometheus query failed: {data}")
                return {}

            results = {}
            for item in data.get("data", {}).get("result", []):
                metric = item.get("metric", {})

                if label_key:
                    service = metric.get(label_key, "unknown")
                else:
                    # Try common label names for service identification
                    service = (
                        metric.get("destination_workload")
                        or metric.get("pod")
                        or metric.get("container")
                        or metric.get("deployment")
                        or "unknown"
                    )

                # Extract service name (strip pod suffix if present)
                service = self._normalize_service_name(service)

                value = float(item.get("value", [0, 0])[1])

                # Replace NaN/inf with 0.0
                if value != value or value == float('inf') or value == float('-inf'):
                    value = 0.0

                results[service] = value

            return results

        except requests.RequestException as e:
            logger.error(f"Prometheus query error: {e}")
            return {}
        except (ValueError, IndexError) as e:
            logger.error(f"Failed to parse Prometheus response: {e}")
            return {}

    def _normalize_service_name(self, raw_name: str) -> str:
        """
        Normalize pod/container name to service name.

        E.g., 'frontend-6b5d4c7f9-abc12' → 'frontend'
        """
        # Split on common K8s suffixes
        parts = raw_name.split("-")
        # Remove hash-like suffixes (replicaset hash + pod hash)
        clean_parts = []
        for part in parts:
            # K8s hashes are typically 5-10 alphanumeric chars
            if len(part) <= 10 and part.isalnum() and not part.isalpha():
                break
            clean_parts.append(part)
        return "-".join(clean_parts) if clean_parts else raw_name

    def collect_cpu(self, services: List[str], interval: str = "1m") -> Dict[str, float]:
        """
        Collect CPU usage per service.

        Uses label_replace to extract service name from pod name
        (strips replicaset hash and pod hash suffixes).

        Returns: {service_name: cpu_cores}
        """
        query = (
            f'sum(label_replace('
            f'rate(container_cpu_usage_seconds_total{{'
            f'namespace="{self.namespace}",container!="",container!="POD",container!="istio-proxy"'
            f'}}[{interval}]),'
            f'"svc", "$1", "pod", "^(.*)-[a-z0-9]+-[a-z0-9]+$"'
            f')) by (svc)'
        )
        return self._query(query, label_key="svc")

    def collect_memory(self, services: List[str]) -> Dict[str, float]:
        """
        Collect memory usage per service in bytes.

        Returns: {service_name: memory_bytes}
        """
        query = (
            f'sum(label_replace('
            f'container_memory_working_set_bytes{{'
            f'namespace="{self.namespace}",container!="",container!="POD",container!="istio-proxy"'
            f'}},'
            f'"svc", "$1", "pod", "^(.*)-[a-z0-9]+-[a-z0-9]+$"'
            f')) by (svc)'
        )
        return self._query(query, label_key="svc")

    def collect_latency_p95(self, services: List[str], interval: str = "1m") -> Dict[str, float]:
        """
        Collect P95 latency per service in milliseconds.

        Uses Istio metrics. Services with no traffic return 0.0 (not NaN).

        Returns: {service_name: latency_ms}
        """
        query = (
            f'histogram_quantile(0.95, '
            f'sum(rate(istio_request_duration_milliseconds_bucket{{'
            f'destination_workload_namespace="{self.namespace}"'
            f'}}[{interval}])) by (destination_workload, le))'
        )
        raw = self._query(query, label_key="destination_workload")

        # Replace NaN/inf with 0.0 — services with no traffic have no latency
        cleaned = {}
        for svc in services:
            val = raw.get(svc, 0.0)
            if val != val or val == float('inf') or val == float('-inf'):  # NaN check
                val = 0.0
            cleaned[svc] = val

        return cleaned

    def collect_error_rate(self, services: List[str], interval: str = "1m") -> Dict[str, float]:
        """
        Collect error rate (5xx responses / total responses) per service.

        Returns: {service_name: error_rate} where 0.0 = no errors, 1.0 = all errors
        """
        total_query = (
            f'sum(rate(istio_requests_total{{'
            f'destination_workload_namespace="{self.namespace}"'
            f'}}[{interval}])) by (destination_workload)'
        )
        error_query = (
            f'sum(rate(istio_requests_total{{'
            f'destination_workload_namespace="{self.namespace}",'
            f'response_code=~"5.*"'
            f'}}[{interval}])) by (destination_workload)'
        )

        total = self._query(total_query, label_key="destination_workload")
        errors = self._query(error_query, label_key="destination_workload")

        result = {}
        for svc in services:
            t = total.get(svc, 0.0)
            e = errors.get(svc, 0.0)
            result[svc] = (e / t) if t > 0 else 0.0

        return result

    def collect_pod_count(self, services: List[str]) -> Dict[str, int]:
        """
        Collect running pod count per service.

        Returns: {service_name: pod_count}
        """
        query = (
            f'count(label_replace('
            f'container_cpu_usage_seconds_total{{'
            f'namespace="{self.namespace}",container!="",container!="POD",container!="istio-proxy"'
            f'}},'
            f'"svc", "$1", "pod", "^(.*)-[a-z0-9]+-[a-z0-9]+$"'
            f')) by (svc)'
        )
        raw = self._query(query, label_key="svc")
        return {k: max(int(v), 1) for k, v in raw.items()}

    def collect_all(
        self, services: List[str], interval: str = "1m"
    ) -> Dict[str, Dict[str, float]]:
        """
        Collect all metrics for all services in one call.

        Returns: {
            service_name: {
                "cpu": float,
                "memory_bytes": float,
                "latency_ms": float,
                "error_rate": float,
                "pod_count": int
            }
        }
        """
        cpu_data = self.collect_cpu(services, interval)
        mem_data = self.collect_memory(services)
        lat_data = self.collect_latency_p95(services, interval)
        err_data = self.collect_error_rate(services, interval)
        pod_data = self.collect_pod_count(services)

        result = {}
        for svc in services:
            result[svc] = {
                "cpu": cpu_data.get(svc, 0.0),
                "memory_bytes": mem_data.get(svc, 0.0),
                "latency_ms": lat_data.get(svc, 0.0),
                "error_rate": err_data.get(svc, 0.0),
                "pod_count": pod_data.get(svc, 1),
            }

        return result

    def _filter_services(
        self, raw_results: Dict[str, float], known_services: List[str]
    ) -> Dict[str, float]:
        """
        Filter query results to only include known services.

        Handles fuzzy matching since Prometheus labels may not exactly
        match the service names in app_config.yaml.
        """
        filtered = {}
        for svc in known_services:
            # Exact match
            if svc in raw_results:
                filtered[svc] = raw_results[svc]
                continue
            # Fuzzy: check if any key starts with the service name
            for key, val in raw_results.items():
                if key.startswith(svc):
                    filtered[svc] = val
                    break
            else:
                # Service not found in this query's results
                filtered[svc] = 0.0

        return filtered
