"""
Reward Function — Definition 3 from the paper.

R(st, at, st+1) = w_CPU · ΔCPU + w_MEM · ΔMEM + w_LAT · ΔLAT + R_penalty

Where:
    ΔCPU = (CPU_t - CPU_{t+1}) / CPU_max · 𝟙(CPU_{t+1} ≤ τ_CPU)
    ΔMEM = (MEM_t - MEM_{t+1}) / MEM_max · 𝟙(MEM_{t+1} ≤ τ_MEM)
    ΔLAT = (LAT_t - LAT_{t+1}) / LAT_max · 𝟙(LAT_{t+1} ≤ τ_LAT)
    R_penalty = -λ · 𝟙(adaptation_frequency > τ_adapt)

The indicator function 𝟙(·) returns 1 if the condition holds, 0 otherwise.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict

from .state import State

logger = logging.getLogger(__name__)


@dataclass
class RewardComponents:
    """Breakdown of reward computation for logging and debugging."""
    delta_cpu: float
    delta_memory: float
    delta_latency: float
    penalty: float
    total: float
    # Whether thresholds were satisfied (indicator function values)
    cpu_within_threshold: bool
    memory_within_threshold: bool
    latency_within_threshold: bool
    adaptation_frequency_exceeded: bool


class RewardFunction:
    """
    Computes the reward signal for AMOF's DQN agent.

    Implements Definition 3 exactly. All weights and thresholds are read
    from framework_config.yaml — nothing is hardcoded.
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: Reward configuration from framework_config.yaml['reward']
        """
        # Weights
        weights = config.get("weights", {})
        self.w_cpu = weights.get("w_cpu", 0.4)
        self.w_memory = weights.get("w_memory", 0.3)
        self.w_latency = weights.get("w_latency", 0.3)

        # Thresholds (τ values)
        thresholds = config.get("thresholds", {})
        self.tau_cpu = thresholds.get("tau_cpu", 0.70)
        self.tau_memory = thresholds.get("tau_memory", 0.80)
        self.tau_latency_ms = thresholds.get("tau_latency_ms", 500.0)

        # Normalization bounds (for Δ computation)
        self.cpu_max = 1.0        # Normalized CPU is already in [0, 1]
        self.memory_max = 1.0     # Normalized memory is already in [0, 1]
        self.latency_max = 1.0    # Normalized latency is already in [0, 1]

        # Penalty configuration
        penalty_config = config.get("penalty", {})
        self.lambda_penalty = penalty_config.get("lambda", 0.1)
        self.tau_adapt_frequency = penalty_config.get("tau_adapt_frequency", 5)
        self.window_seconds = penalty_config.get("window_seconds", 300)

        # Track adaptation timestamps for frequency penalty
        self._adaptation_timestamps: deque = deque()

        # Validate weights sum to ~1.0
        weight_sum = self.w_cpu + self.w_memory + self.w_latency
        if abs(weight_sum - 1.0) > 0.01:
            logger.warning(
                f"Reward weights sum to {weight_sum:.3f}, expected ~1.0. "
                f"w_cpu={self.w_cpu}, w_mem={self.w_memory}, w_lat={self.w_latency}"
            )

        logger.info(
            f"RewardFunction initialized: "
            f"weights=({self.w_cpu}, {self.w_memory}, {self.w_latency}), "
            f"thresholds=(τ_cpu={self.tau_cpu}, τ_mem={self.tau_memory}, "
            f"τ_lat={self.tau_latency_ms}ms), "
            f"penalty=(λ={self.lambda_penalty}, τ_adapt={self.tau_adapt_frequency})"
        )

    def compute(self, state_t: State, state_t1: State) -> RewardComponents:
        """
        Compute reward R(st, at, st+1).

        This is the EXACT implementation of Definition 3 from the paper.

        Args:
            state_t: State before action (st)
            state_t1: State after action (st+1)

        Returns:
            RewardComponents with full breakdown
        """
        # --- Indicator functions ---
        # 𝟙(CPU_{t+1} ≤ τ_CPU)
        cpu_within = state_t1.cpu <= self.tau_cpu
        # 𝟙(MEM_{t+1} ≤ τ_MEM)
        mem_within = state_t1.memory <= self.tau_memory
        # 𝟙(LAT_{t+1} ≤ τ_LAT)  — compare raw latency against threshold
        lat_within = state_t1.raw_latency_ms <= self.tau_latency_ms

        # --- Delta computations ---
        # ΔCPU = (CPU_t - CPU_{t+1}) / CPU_max · 𝟙(CPU_{t+1} ≤ τ_CPU)
        delta_cpu = ((state_t.cpu - state_t1.cpu) / self.cpu_max) * (1.0 if cpu_within else 0.0)

        # ΔMEM = (MEM_t - MEM_{t+1}) / MEM_max · 𝟙(MEM_{t+1} ≤ τ_MEM)
        delta_memory = ((state_t.memory - state_t1.memory) / self.memory_max) * (1.0 if mem_within else 0.0)

        # ΔLAT = (LAT_t - LAT_{t+1}) / LAT_max · 𝟙(LAT_{t+1} ≤ τ_LAT)
        delta_latency = ((state_t.latency - state_t1.latency) / self.latency_max) * (1.0 if lat_within else 0.0)

        # --- Penalty ---
        # R_penalty = -λ · 𝟙(adaptation_frequency > τ_adapt)
        freq_exceeded = self._check_adaptation_frequency()
        penalty = -self.lambda_penalty if freq_exceeded else 0.0

        # Record this adaptation
        self._adaptation_timestamps.append(time.time())

        # --- Total reward ---
        # R = w_CPU · ΔCPU + w_MEM · ΔMEM + w_LAT · ΔLAT + R_penalty
        total = (
            self.w_cpu * delta_cpu
            + self.w_memory * delta_memory
            + self.w_latency * delta_latency
            + penalty
        )

        result = RewardComponents(
            delta_cpu=delta_cpu,
            delta_memory=delta_memory,
            delta_latency=delta_latency,
            penalty=penalty,
            total=total,
            cpu_within_threshold=cpu_within,
            memory_within_threshold=mem_within,
            latency_within_threshold=lat_within,
            adaptation_frequency_exceeded=freq_exceeded,
        )

        logger.debug(
            f"Reward computed: ΔCPU={delta_cpu:.4f}, ΔMEM={delta_memory:.4f}, "
            f"ΔLAT={delta_latency:.4f}, penalty={penalty:.4f}, total={total:.4f}"
        )

        return result

    def _check_adaptation_frequency(self) -> bool:
        """
        Check if adaptation frequency exceeds τ_adapt within the window.

        Returns True if the indicator function 𝟙(frequency > τ_adapt) = 1.
        """
        now = time.time()
        window_start = now - self.window_seconds

        # Remove timestamps outside the window
        while self._adaptation_timestamps and self._adaptation_timestamps[0] < window_start:
            self._adaptation_timestamps.popleft()

        return len(self._adaptation_timestamps) > self.tau_adapt_frequency

    def reset_frequency_tracker(self):
        """Reset the adaptation frequency tracker (e.g., between experiments)."""
        self._adaptation_timestamps.clear()
