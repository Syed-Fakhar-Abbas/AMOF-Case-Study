"""
AMOF Controller — Algorithm 1 from the paper.

The main runtime loop that:
    1. Collects state from monitoring
    2. RFC detects degradation
    3. If degraded: DQN selects action
    4. Execute action on Kubernetes
    5. Observe new state, compute reward
    6. Store transition, fine-tune DQN online
    7. Repeat

This is the core of the AMOF framework — the integration point
for all other modules.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import torch

from amof.state import State
from amof.actions import Action, ActionExecutor
from amof.reward import RewardFunction
from amof.rfc.trainer import RFCDetector
from amof.dqn.trainer import DQNAgent
from amof.dqn.network import DQNNetwork
from amof.dqn.replay_buffer import ReplayBuffer
from amof.metrics.unified_collector import UnifiedCollector

logger = logging.getLogger(__name__)


class AMOFController:
    """
    The AMOF runtime controller — Algorithm 1 implementation.

    Integrates RFC (degradation detection) with DQN (action selection)
    and performs online fine-tuning of the DQN during execution.
    """

    def __init__(
        self,
        framework_config: Dict,
        app_config: Dict,
        rfc_model_path: str,
        dqn_model_path: str,
    ):
        self.fw_config = framework_config
        self.app_config = app_config
        self.namespace = app_config["app"]["namespace"]
        self.kubectl = app_config["app"].get("kubectl_prefix", "microk8s kubectl")
        self.services = app_config["services"]
        self.scalable_services = [
            name for name, cfg in self.services.items() if cfg.get("scalable", False)
        ]

        monitoring = framework_config["monitoring"]
        self.interval = monitoring.get("collection_interval_seconds", 10)

        # --- Load trained models ---
        self.rfc = RFCDetector(rfc_model_path)
        self.dqn_agent = DQNAgent(dqn_model_path)

        # --- Online fine-tuning setup ---
        dqn_config = framework_config["dqn"]
        self.online_lr = dqn_config.get("learning_rate", 0.001) * 0.1  # Lower LR for fine-tuning
        self.gamma = dqn_config.get("gamma", 0.95)
        self.batch_size = dqn_config.get("batch_size", 32)

        # Create a trainable copy of the DQN for online updates
        self.online_net = DQNNetwork(
            state_size=dqn_config.get("state_size", 6),
            action_size=dqn_config.get("action_size", 4),
            hidden_layers=dqn_config.get("hidden_layers", [128, 64]),
        )
        self.online_net.load_state_dict(self.dqn_agent.net.state_dict())
        self.target_net = DQNNetwork(
            state_size=dqn_config.get("state_size", 6),
            action_size=dqn_config.get("action_size", 4),
            hidden_layers=dqn_config.get("hidden_layers", [128, 64]),
        )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.online_lr)
        self.loss_fn = torch.nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(capacity=5000)
        self.target_update_freq = dqn_config.get("target_update_frequency", 10)
        self.online_steps = 0

        # Exploration for online learning
        self.epsilon = 0.1  # Low exploration since we have a pre-trained model
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.999

        # --- Reward function ---
        self.reward_fn = RewardFunction(framework_config["reward"])

        # --- Action executor ---
        scaling_config = framework_config.get("scaling", {})
        action_config = framework_config.get("actions", {})
        action_config["min_replicas"] = scaling_config.get("min_replicas", 1)
        action_config["max_replicas"] = scaling_config.get("max_replicas", 10)
        action_config["cooldown_seconds"] = scaling_config.get("cooldown_seconds", 60)
        self.executor = ActionExecutor(action_config, self.namespace, self.kubectl)

        # --- Action cooldown per service ---
        self.action_cooldown = scaling_config.get("cooldown_seconds", 30)
        self._last_action_time: Dict[str, float] = {}

        # --- Metrics collector ---
        self.collector = UnifiedCollector(framework_config, app_config)

        # --- Logging ---
        self.adaptation_log = []
        self.total_adaptations = 0
        self.total_detections = 0

        logger.info(
            f"AMOF Controller initialized: "
            f"{len(self.scalable_services)} scalable services, "
            f"interval={self.interval}s, online_lr={self.online_lr}"
        )

    def run(self, duration_seconds: int, output_dir: str, experiment_name: str = "") -> Dict:
        """
        Run the AMOF controller for a specified duration.

        This implements Algorithm 1 from the paper.

        Args:
            duration_seconds: How long to run
            output_dir: Directory to save adaptation log
            experiment_name: Experiment identifier

        Returns: Summary metrics dict
        """
        logger.info(f"[AMOF] Starting controller for {duration_seconds}s")
        os.makedirs(output_dir, exist_ok=True)

        start_time = time.time()
        step = 0
        previous_states: Dict[str, State] = {}

        while (time.time() - start_time) < duration_seconds:
            step += 1
            loop_start = time.time()

            try:
                # Step 1: Collect current state for all services
                current_states = self.collector.collect()

                for svc in self.scalable_services:
                    if svc not in current_states:
                        continue

                    state = current_states[svc]
                    state_vector = state.to_vector()

                    # Step 2: RFC — detect degradation
                    is_degraded = self.rfc.predict(state_vector)
                    degradation_prob = self.rfc.predict_proba(state_vector)

                    if is_degraded:
                        self.total_detections += 1

                        # Check cooldown — skip if we acted on this service recently
                        now = time.time()
                        last_action = self._last_action_time.get(svc, 0)
                        if now - last_action < self.action_cooldown:
                            logger.debug(
                                f"  [AMOF] {svc}: DEGRADED but in cooldown "
                                f"({self.action_cooldown - (now - last_action):.0f}s remaining)"
                            )
                            continue

                        # Step 3: DQN — select action
                        action_idx = self._select_action_online(state_vector)
                        action = Action.from_index(action_idx)
                        current_replicas = self.executor.get_current_replicas(svc)

                        logger.info(
                            f"  [AMOF] {svc}: DEGRADED (p={degradation_prob:.2f}) "
                            f"→ {action.name} (replicas={current_replicas})"
                        )

                        # Step 4: Execute action
                        result = self.executor.execute(action, svc, current_replicas)

                        if result.success:
                            self.total_adaptations += 1
                            self._last_action_time[svc] = time.time()

                            # Step 5: Wait briefly and observe new state
                            time.sleep(min(5, self.interval // 2))
                            new_states = self.collector.collect()
                            new_state = new_states.get(svc, state)
                            new_vector = new_state.to_vector()

                            # Step 6: Compute reward
                            reward_result = self.reward_fn.compute(state, new_state)

                            # Step 7: Store transition for online learning
                            self.replay_buffer.push(
                                state=state_vector,
                                action=action_idx,
                                reward=reward_result.total,
                                next_state=new_vector,
                                done=False,
                            )

                            # Step 8: Online fine-tune DQN
                            train_loss = self._online_train_step()

                            # Log adaptation
                            self.adaptation_log.append({
                                "timestamp": datetime.utcnow().isoformat(),
                                "step": step,
                                "service": svc,
                                "degradation_prob": degradation_prob,
                                "action": action.name,
                                "action_idx": action_idx,
                                "reward": reward_result.total,
                                "reward_cpu": reward_result.delta_cpu,
                                "reward_mem": reward_result.delta_memory,
                                "reward_lat": reward_result.delta_latency,
                                "reward_penalty": reward_result.penalty,
                                "state_before": state_vector.tolist(),
                                "state_after": new_vector.tolist(),
                                "replicas_before": current_replicas,
                                "success": result.success,
                                "train_loss": train_loss,
                            })

                            logger.info(
                                f"    reward={reward_result.total:.4f} "
                                f"(cpu={reward_result.delta_cpu:.4f}, "
                                f"mem={reward_result.delta_memory:.4f}, "
                                f"lat={reward_result.delta_latency:.4f})"
                            )

                    # Store for next iteration
                    previous_states[svc] = state

            except Exception as e:
                logger.error(f"  [AMOF] Controller error at step {step}: {e}")

            # Wait for next interval
            elapsed = time.time() - loop_start
            sleep_time = max(0, self.interval - elapsed)
            time.sleep(sleep_time)

        # Save adaptation log
        log_path = os.path.join(output_dir, f"{experiment_name}_adaptations.json")
        with open(log_path, "w") as f:
            json.dump(self.adaptation_log, f, indent=2)

        # Save fine-tuned model
        model_path = os.path.join(output_dir, f"{experiment_name}_dqn_finetuned.pth")
        torch.save({
            "model_state_dict": self.online_net.state_dict(),
            "config": self.fw_config["dqn"],
        }, model_path)

        summary = {
            "duration_seconds": duration_seconds,
            "total_steps": step,
            "total_detections": self.total_detections,
            "total_adaptations": self.total_adaptations,
            "adaptations_per_minute": self.total_adaptations / (duration_seconds / 60),
            "detection_rate": self.total_detections / max(step * len(self.scalable_services), 1),
            "online_training_steps": self.online_steps,
            "buffer_size": len(self.replay_buffer),
            "final_epsilon": self.epsilon,
            "adaptation_log_path": log_path,
            "finetuned_model_path": model_path,
        }

        # Compute average reward from adaptations
        if self.adaptation_log:
            rewards = [a["reward"] for a in self.adaptation_log]
            summary["avg_reward"] = float(np.mean(rewards))
            summary["reward_trend_first_half"] = float(np.mean(rewards[:len(rewards)//2]))
            summary["reward_trend_second_half"] = float(np.mean(rewards[len(rewards)//2:]))

            # Action distribution
            action_counts = {}
            for a in self.adaptation_log:
                name = a["action"]
                action_counts[name] = action_counts.get(name, 0) + 1
            summary["action_distribution"] = action_counts

        logger.info(f"\n[AMOF] Controller Summary:")
        logger.info(f"  Steps: {step}")
        logger.info(f"  Detections: {self.total_detections}")
        logger.info(f"  Adaptations: {self.total_adaptations}")
        logger.info(f"  Online training steps: {self.online_steps}")
        if "avg_reward" in summary:
            logger.info(f"  Avg reward: {summary['avg_reward']:.4f}")
            logger.info(f"  Reward trend: {summary['reward_trend_first_half']:.4f} → {summary['reward_trend_second_half']:.4f}")
            logger.info(f"  Action distribution: {summary.get('action_distribution', {})}")

        return summary

    def _select_action_online(self, state_vector: np.ndarray) -> int:
        """Select action using online network with epsilon-greedy."""
        if np.random.random() < self.epsilon:
            return np.random.randint(0, Action.size())

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
            q_values = self.online_net(state_tensor)
            return int(q_values.argmax(1).item())

    def _online_train_step(self) -> Optional[float]:
        """
        Perform one online training step on the DQN.

        Returns: Loss value or None if buffer too small
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Current Q-values
        q_values = self.online_net(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = self.loss_fn(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        self.online_steps += 1

        # Update target network periodically
        if self.online_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def reset(self):
        """Reset controller state between experiments."""
        self.adaptation_log = []
        self.total_adaptations = 0
        self.total_detections = 0
        self._last_action_time = {}
        self.reward_fn.reset_frequency_tracker()
