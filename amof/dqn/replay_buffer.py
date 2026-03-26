"""
Experience Replay Buffer for DQN Training

Stores (state, action, reward, next_state, done) transitions
and provides uniform random sampling for training batches.
"""

import random
from collections import deque, namedtuple
from typing import List, Tuple

import numpy as np
import torch

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


class ReplayBuffer:
    """
    Fixed-size circular buffer for experience replay.

    Stores transitions and provides random mini-batch sampling
    to break temporal correlations in training data.
    """

    def __init__(self, capacity: int = 10000, seed: int = 42):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        random.seed(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a transition."""
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch.

        Returns: (states, actions, rewards, next_states, dones) as tensors
        """
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))

        states = torch.FloatTensor(np.array(batch.state))
        actions = torch.LongTensor(batch.action)
        rewards = torch.FloatTensor(batch.reward)
        next_states = torch.FloatTensor(np.array(batch.next_state))
        dones = torch.FloatTensor(batch.done)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for a batch."""
        return len(self.buffer) >= batch_size
