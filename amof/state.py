"""
State Space — Definition 1 from the paper.

S = {(cpu, mem, lat, gran, coup, coh) | cpu, mem, lat ∈ [0,1], gran, coup, coh ∈ [0,1]}

Each variable represents a normalized dimension of resource usage or
architectural configuration. This module constructs the state vector from
raw monitoring data and design metrics.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class State:
    """
    Represents the environment state at time t.

    All values are normalized to [0, 1] as required by Definition 1.
    Raw (unnormalized) values are stored separately for logging/analysis.
    """
    # --- Normalized values (used by RFC and DQN) ---
    cpu: float = 0.0          # CPU utilization [0, 1]
    memory: float = 0.0       # Memory utilization [0, 1]
    latency: float = 0.0      # Latency (normalized) [0, 1]
    granularity: float = 0.0  # Service granularity [0, 1]
    coupling: float = 0.0     # Inter-service coupling [0, 1]
    cohesion: float = 0.0     # Service cohesion [0, 1]

    # --- Raw values (for logging and reward computation) ---
    raw_cpu: float = 0.0            # CPU cores or percentage
    raw_memory: float = 0.0         # Memory in bytes
    raw_latency_ms: float = 0.0     # Latency in milliseconds
    raw_granularity: float = 0.0
    raw_coupling: float = 0.0
    raw_cohesion: float = 0.0

    # --- Metadata ---
    timestamp: str = ""
    service: str = ""

    def to_vector(self) -> np.ndarray:
        """
        Convert to the 6-dimensional numpy vector for model input.

        Order matches Definition 1: (cpu, mem, lat, gran, coup, coh)
        """
        return np.array([
            self.cpu,
            self.memory,
            self.latency,
            self.granularity,
            self.coupling,
            self.cohesion
        ], dtype=np.float32)

    def to_dict(self) -> Dict:
        """Convert to dictionary for CSV/JSON logging."""
        return {
            "timestamp": self.timestamp,
            "service": self.service,
            "cpu": self.cpu,
            "memory": self.memory,
            "latency": self.latency,
            "granularity": self.granularity,
            "coupling": self.coupling,
            "cohesion": self.cohesion,
            "raw_cpu": self.raw_cpu,
            "raw_memory": self.raw_memory,
            "raw_latency_ms": self.raw_latency_ms,
            "raw_granularity": self.raw_granularity,
            "raw_coupling": self.raw_coupling,
            "raw_cohesion": self.raw_cohesion,
        }

    def validate(self) -> bool:
        """
        Verify all normalized values are in [0, 1].

        Returns False if any value is out of range — indicates a
        normalization bug that must be fixed before proceeding.
        """
        for name, val in [
            ("cpu", self.cpu), ("memory", self.memory),
            ("latency", self.latency), ("granularity", self.granularity),
            ("coupling", self.coupling), ("cohesion", self.cohesion),
        ]:
            if not (0.0 <= val <= 1.0):
                print(f"[STATE VALIDATION FAILED] {name}={val} is outside [0, 1]")
                return False
        return True

    @staticmethod
    def dimension_names() -> list:
        """Return ordered list of state dimension names."""
        return ["cpu", "memory", "latency", "granularity", "coupling", "cohesion"]

    @staticmethod
    def size() -> int:
        """State vector dimensionality — must be 6 per Definition 1."""
        return 6


class StateNormalizer:
    """
    Normalizes raw metric values to [0, 1] for state construction.

    Uses configurable bounds. Values outside bounds are clipped to [0, 1].
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: Dictionary with normalization bounds.
                    Expected keys: cpu_max, memory_max_bytes, latency_max_ms
        """
        # Resource metrics bounds
        self.cpu_max = config.get("cpu_max", 1.0)             # 1.0 = 100% of 1 core
        self.memory_max_bytes = config.get("memory_max_bytes", 2 * 1024**3)  # 2 GB default
        self.latency_max_ms = config.get("latency_max_ms", 2000.0)           # 2000ms default

    def normalize_cpu(self, raw_cpu: float) -> float:
        """Normalize CPU usage to [0, 1]."""
        return float(np.clip(raw_cpu / self.cpu_max, 0.0, 1.0))

    def normalize_memory(self, raw_memory_bytes: float) -> float:
        """Normalize memory usage to [0, 1]."""
        return float(np.clip(raw_memory_bytes / self.memory_max_bytes, 0.0, 1.0))

    def normalize_latency(self, raw_latency_ms: float) -> float:
        """Normalize latency to [0, 1]. NaN/inf → 0.0."""
        if raw_latency_ms != raw_latency_ms or raw_latency_ms == float('inf'):
            return 0.0
        return float(np.clip(raw_latency_ms / self.latency_max_ms, 0.0, 1.0))

    def build_state(
        self,
        raw_cpu: float,
        raw_memory_bytes: float,
        raw_latency_ms: float,
        coupling: float,
        cohesion: float,
        granularity: float,
        timestamp: str = "",
        service: str = "",
    ) -> State:
        """
        Construct a fully normalized State from raw metrics.

        Design metrics (coupling, cohesion, granularity) are expected to
        already be in [0, 1] from the design_metrics module.

        Args:
            raw_cpu: CPU usage (cores or ratio)
            raw_memory_bytes: Memory usage in bytes
            raw_latency_ms: P95 latency in milliseconds
            coupling: Normalized coupling score [0, 1]
            cohesion: Normalized cohesion score [0, 1]
            granularity: Normalized granularity score [0, 1]
            timestamp: ISO timestamp string
            service: Service name

        Returns:
            State with all normalized values and raw values preserved.
        """
        # Clip design metrics to [0, 1] as safety measure
        coupling = float(np.clip(coupling, 0.0, 1.0))
        cohesion = float(np.clip(cohesion, 0.0, 1.0))
        granularity = float(np.clip(granularity, 0.0, 1.0))

        state = State(
            cpu=self.normalize_cpu(raw_cpu),
            memory=self.normalize_memory(raw_memory_bytes),
            latency=self.normalize_latency(raw_latency_ms),
            granularity=granularity,
            coupling=coupling,
            cohesion=cohesion,
            raw_cpu=raw_cpu,
            raw_memory=raw_memory_bytes,
            raw_latency_ms=raw_latency_ms,
            raw_granularity=granularity,
            raw_coupling=coupling,
            raw_cohesion=cohesion,
            timestamp=timestamp,
            service=service,
        )

        # Validate — fail loudly if normalization is broken
        if not state.validate():
            raise ValueError(
                f"State validation failed for service={service} at {timestamp}. "
                f"Raw values: cpu={raw_cpu}, mem={raw_memory_bytes}, lat={raw_latency_ms}, "
                f"coup={coupling}, coh={cohesion}, gran={granularity}"
            )

        return state
