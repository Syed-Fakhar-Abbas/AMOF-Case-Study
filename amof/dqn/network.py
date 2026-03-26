"""
DQN Network Architecture

Neural network for Q-value estimation in the AMOF decision engine.

Input:  State vector of size 6 (Definition 1: cpu, mem, lat, gran, coup, coh)
Output: Q-values for 4 actions (Definition 2: Split, Merge, Reconfigure, Adjust)

Architecture is configurable via framework_config.yaml.
"""

import torch
import torch.nn as nn
from typing import List


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for action-value estimation.

    Maps state → Q(s, a) for all actions.
    """

    def __init__(
        self,
        state_size: int = 6,
        action_size: int = 4,
        hidden_layers: List[int] = None,
        dropout: float = 0.2,
    ):
        """
        Args:
            state_size: Dimension of state vector (6 per Definition 1)
            action_size: Number of discrete actions (4 per Definition 2)
            hidden_layers: List of hidden layer sizes [128, 64] default
            dropout: Dropout rate for regularization
        """
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [128, 64]

        # Validate against paper definitions
        assert state_size == 6, (
            f"State size must be 6 per Definition 1, got {state_size}"
        )
        assert action_size == 4, (
            f"Action size must be 4 per Definition 2, got {action_size}"
        )

        # Build network layers dynamically
        layers = []
        prev_size = state_size

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        # Output layer: Q-value for each action
        layers.append(nn.Linear(prev_size, action_size))

        self.network = nn.Sequential(*layers)

        # Initialize weights (Xavier for better convergence)
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for all linear layers."""
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state → Q-values.

        Args:
            state: Tensor of shape (batch_size, 6) or (6,)

        Returns:
            Q-values tensor of shape (batch_size, 4) or (4,)
        """
        return self.network(state)

    def get_architecture_summary(self) -> str:
        """Return human-readable architecture description."""
        lines = [f"DQN Architecture:"]
        for i, layer in enumerate(self.network):
            lines.append(f"  Layer {i}: {layer}")
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines.append(f"  Total parameters: {total_params}")
        lines.append(f"  Trainable parameters: {trainable}")
        return "\n".join(lines)
