"""
DQN Trainer — Deep Q-Network for Action Selection

Trains the DQN on baseline experiment data using an offline RL approach.
The agent learns which action would have been optimal at each state
by simulating transitions from collected data.

Implements Definition 4 (Convergence): training stops when
|R_avg(t) - R_avg(t-window)| < epsilon

Usage:
    python -m amof.dqn.trainer \
        --data case_studies/online_boutique/data/raw \
        --output case_studies/online_boutique/data/models \
        --framework-config config/framework_config.yaml
"""

import argparse
import glob
import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from amof.dqn.network import DQNNetwork
from amof.dqn.replay_buffer import ReplayBuffer
from amof.state import State
from amof.actions import Action
from amof.reward import RewardFunction

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = ["cpu", "memory", "latency", "coupling", "cohesion", "granularity"]
RAW_COLUMNS = ["raw_cpu", "raw_memory_bytes", "raw_latency_ms"]


class DQNTrainer:
    """
    Trains the DQN using offline experience from baseline experiments.

    Approach: Build synthetic transitions from consecutive time steps in
    the baseline data, compute rewards, and train using standard DQN
    with experience replay and target network.
    """

    def __init__(self, dqn_config: Dict, reward_config: Dict):
        self.config = dqn_config
        self.state_size = dqn_config.get("state_size", 6)
        self.action_size = dqn_config.get("action_size", 4)
        hidden = dqn_config.get("hidden_layers", [128, 64])
        dropout = dqn_config.get("dropout", 0.2)
        lr = dqn_config.get("learning_rate", 0.001)
        self.gamma = dqn_config.get("gamma", 0.95)
        self.batch_size = dqn_config.get("batch_size", 32)
        self.buffer_size = dqn_config.get("replay_buffer_size", 10000)
        self.target_update_freq = dqn_config.get("target_update_frequency", 10)
        self.max_episodes = dqn_config.get("max_episodes", 1000)

        # Convergence (Definition 4)
        conv = dqn_config.get("convergence", {})
        self.epsilon_conv = conv.get("epsilon", 0.001)
        self.conv_window = conv.get("window", 100)

        # Exploration
        self.epsilon = dqn_config.get("epsilon_start", 1.0)
        self.epsilon_end = dqn_config.get("epsilon_end", 0.01)
        self.epsilon_decay = dqn_config.get("epsilon_decay", 0.995)

        # Networks
        self.policy_net = DQNNetwork(self.state_size, self.action_size, hidden, dropout)
        self.target_net = DQNNetwork(self.state_size, self.action_size, hidden, dropout)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        # Replay buffer
        self.buffer = ReplayBuffer(capacity=self.buffer_size)

        # Reward function
        self.reward_fn = RewardFunction(reward_config)

    def load_transitions(self, data_dir: str) -> int:
        """
        Build transitions from baseline CSV files.

        For each service's consecutive time steps (s_t, s_{t+1}), create
        a transition with the action that best explains the state change,
        and compute the reward.

        Returns: Number of transitions created
        """
        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        logger.info(f"Loading transitions from {len(csv_files)} files")

        total_transitions = 0

        for f in csv_files:
            try:
                df = pd.read_csv(f)
                if not all(col in df.columns for col in FEATURE_COLUMNS):
                    continue

                # Process each service separately
                for svc in df["service"].unique():
                    svc_df = df[df["service"] == svc].sort_values("timestamp").reset_index(drop=True)

                    if len(svc_df) < 2:
                        continue

                    for i in range(len(svc_df) - 1):
                        row_t = svc_df.iloc[i]
                        row_t1 = svc_df.iloc[i + 1]

                        state_t = np.array([row_t[c] for c in FEATURE_COLUMNS], dtype=np.float32)
                        state_t1 = np.array([row_t1[c] for c in FEATURE_COLUMNS], dtype=np.float32)

                        # Skip if NaN
                        if np.any(np.isnan(state_t)) or np.any(np.isnan(state_t1)):
                            continue

                        # Determine best action based on state change
                        action = self._infer_action(state_t, state_t1)

                        # Compute reward
                        s_t = self._array_to_state(state_t, row_t)
                        s_t1 = self._array_to_state(state_t1, row_t1)
                        reward_result = self.reward_fn.compute(s_t, s_t1)

                        self.buffer.push(
                            state=state_t,
                            action=action,
                            reward=reward_result.total,
                            next_state=state_t1,
                            done=False,
                        )
                        total_transitions += 1

            except Exception as e:
                logger.warning(f"Error processing {f}: {e}")

        logger.info(f"Created {total_transitions} transitions in replay buffer")
        self.reward_fn.reset_frequency_tracker()
        return total_transitions

    def _infer_action(self, state_t: np.ndarray, state_t1: np.ndarray) -> int:
        """
        Infer which action best explains the transition from state_t to state_t1.

        Heuristic:
            - CPU/memory decreased significantly → Merge (scale in helped)
            - CPU/memory increased → Split (more resources needed)
            - Latency changed with coupling change → Reconfigure coupling
            - Cohesion changed → Adjust cohesion
        """
        cpu_delta = state_t1[0] - state_t[0]
        mem_delta = state_t1[1] - state_t[1]
        lat_delta = state_t1[2] - state_t[2]
        coup_delta = abs(state_t1[3] - state_t[3])
        coh_delta = abs(state_t1[4] - state_t[4])

        # Score each action based on what would explain this transition
        scores = np.zeros(4)

        # Split (scale out) — good when load is increasing
        if cpu_delta > 0.05 or mem_delta > 0.05:
            scores[Action.SPLIT] = cpu_delta + mem_delta

        # Merge (scale in) — good when resources are underutilized
        if cpu_delta < -0.05 or mem_delta < -0.05:
            scores[Action.MERGE] = abs(cpu_delta) + abs(mem_delta)

        # Reconfigure coupling — good when coupling/latency changes
        if coup_delta > 0.01 or abs(lat_delta) > 0.05:
            scores[Action.RECONFIGURE_COUPLING] = coup_delta + abs(lat_delta) * 0.5

        # Adjust cohesion — good when cohesion changes
        if coh_delta > 0.01:
            scores[Action.ADJUST_COHESION] = coh_delta

        # Return action with highest score, or random if all zero
        if scores.sum() == 0:
            return np.random.randint(0, 4)
        return int(np.argmax(scores))

    def _array_to_state(self, arr: np.ndarray, row: pd.Series) -> State:
        """Convert feature array + CSV row to a State object."""
        return State(
            cpu=arr[0], memory=arr[1], latency=arr[2],
            granularity=arr[3], coupling=arr[4], cohesion=arr[5],
            raw_cpu=row.get("raw_cpu", 0.0),
            raw_memory=row.get("raw_memory_bytes", 0.0),
            raw_latency_ms=row.get("raw_latency_ms", 0.0),
        )

    def train(self) -> Dict:
        """
        Train the DQN using experience replay.

        Implements Definition 4 convergence criterion.

        Returns: Training metrics
        """
        if not self.buffer.is_ready(self.batch_size):
            raise ValueError(
                f"Buffer has {len(self.buffer)} samples, need at least {self.batch_size}"
            )

        logger.info(
            f"Starting DQN training: max_episodes={self.max_episodes}, "
            f"buffer={len(self.buffer)}, batch={self.batch_size}"
        )

        episode_rewards = []
        episode_losses = []
        converged = False
        convergence_episode = -1

        for episode in range(self.max_episodes):
            # Sample batch
            states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

            # Current Q-values
            q_values = self.policy_net(states)
            q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

            # Target Q-values (Double DQN style)
            with torch.no_grad():
                next_q = self.target_net(next_states).max(1)[0]
                target = rewards + self.gamma * next_q * (1 - dones)

            # Loss and backprop
            loss = self.loss_fn(q_values, target)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
            self.optimizer.step()

            # Track metrics
            episode_losses.append(loss.item())
            episode_rewards.append(rewards.mean().item())

            # Update target network
            if episode % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            # Decay exploration
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

            # Check convergence (Definition 4)
            if episode >= self.conv_window * 2:
                recent = np.mean(episode_rewards[-self.conv_window:])
                previous = np.mean(episode_rewards[-2 * self.conv_window:-self.conv_window])
                if abs(recent - previous) < self.epsilon_conv:
                    if not converged:
                        converged = True
                        convergence_episode = episode
                        logger.info(
                            f"  Converged at episode {episode}: "
                            f"|{recent:.6f} - {previous:.6f}| < {self.epsilon_conv}"
                        )

            # Log progress
            if episode % 100 == 0:
                avg_loss = np.mean(episode_losses[-100:]) if episode_losses else 0
                avg_reward = np.mean(episode_rewards[-100:]) if episode_rewards else 0
                logger.info(
                    f"  Episode {episode}/{self.max_episodes}: "
                    f"loss={avg_loss:.6f}, reward={avg_reward:.6f}, "
                    f"epsilon={self.epsilon:.4f}"
                )

        metrics = {
            "total_episodes": self.max_episodes,
            "converged": converged,
            "convergence_episode": convergence_episode,
            "final_loss": float(np.mean(episode_losses[-100:])),
            "final_reward": float(np.mean(episode_rewards[-100:])),
            "loss_history": [float(x) for x in episode_losses[::10]],  # Every 10th
            "reward_history": [float(x) for x in episode_rewards[::10]],
            "final_epsilon": self.epsilon,
            "buffer_size": len(self.buffer),
            "timestamp": datetime.utcnow().isoformat(),
        }

        logger.info(f"Training complete:")
        logger.info(f"  Converged: {converged} (episode {convergence_episode})")
        logger.info(f"  Final loss: {metrics['final_loss']:.6f}")
        logger.info(f"  Final reward: {metrics['final_reward']:.6f}")

        return metrics

    def select_action(self, state: np.ndarray, explore: bool = False) -> int:
        """
        Select an action for a given state.

        Args:
            state: State vector of shape (6,)
            explore: If True, use epsilon-greedy exploration

        Returns: Action index (0-3)
        """
        if explore and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_size)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax(1).item())

    def save(self, output_dir: str, metrics: Dict):
        """Save model and training metrics."""
        os.makedirs(output_dir, exist_ok=True)

        # Save policy network
        model_path = os.path.join(output_dir, "dqn_model.pth")
        torch.save({
            "model_state_dict": self.policy_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
        }, model_path)
        logger.info(f"Model saved: {model_path}")

        # Save metrics
        metrics_path = os.path.join(output_dir, "dqn_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved: {metrics_path}")

        return model_path, metrics_path


class DQNAgent:
    """
    Loads a trained DQN and selects actions at runtime.

    Used by the AMOF controller during experiments.
    """

    def __init__(self, model_path: str):
        checkpoint = torch.load(model_path, map_location="cpu")
        config = checkpoint.get("config", {})

        self.net = DQNNetwork(
            state_size=config.get("state_size", 6),
            action_size=config.get("action_size", 4),
            hidden_layers=config.get("hidden_layers", [128, 64]),
        )
        self.net.load_state_dict(checkpoint["model_state_dict"])
        self.net.eval()
        logger.info(f"DQN agent loaded from {model_path}")

    def select_action(self, state_vector: np.ndarray) -> int:
        """Select the best action for the current state."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
            q_values = self.net(state_tensor)
            return int(q_values.argmax(1).item())

    def get_q_values(self, state_vector: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
            return self.net(state_tensor).numpy().flatten()


def main():
    parser = argparse.ArgumentParser(description="Train AMOF DQN for action selection")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--framework-config", required=True)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    import yaml
    with open(args.framework_config) as f:
        fw = yaml.safe_load(f)

    trainer = DQNTrainer(fw["dqn"], fw["reward"])

    # Load transitions from baseline data
    n_transitions = trainer.load_transitions(args.data)
    if n_transitions == 0:
        logger.error("No transitions created. Check data.")
        return

    # Train
    metrics = trainer.train()

    # Save
    trainer.save(args.output, metrics)

    # Test action selection on sample states
    print(f"\n{'='*50}")
    print(f"DQN TRAINING COMPLETE")
    print(f"{'='*50}")
    print(f"  Transitions: {n_transitions}")
    print(f"  Converged: {metrics['converged']} (episode {metrics['convergence_episode']})")
    print(f"  Final loss: {metrics['final_loss']:.6f}")
    print(f"  Final reward: {metrics['final_reward']:.6f}")
    print(f"  Model: {args.output}/dqn_model.pth")

    # Demo: show action selection for different states
    print(f"\n  Sample action selections:")
    test_states = {
        "Normal":     [0.3, 0.4, 0.1, 0.3, 0.7, 0.5],
        "High CPU":   [0.9, 0.4, 0.3, 0.3, 0.7, 0.5],
        "High Lat":   [0.5, 0.5, 0.8, 0.6, 0.4, 0.3],
        "Overloaded": [0.9, 0.9, 0.9, 0.6, 0.8, 0.2],
    }
    for name, state in test_states.items():
        action = trainer.select_action(np.array(state, dtype=np.float32))
        print(f"    {name:12s} → {Action.names()[action]}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
