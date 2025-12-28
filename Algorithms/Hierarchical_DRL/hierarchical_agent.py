"""
Hierarchical Agent Coordinator
Manages interaction between high-level DQN and low-level SAC
"""

import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
import torch
from typing import Dict, Any, Tuple, Optional

from Algorithms.Hierarchical_DRL.high_level_dqn import HighLevelDQN
from Algorithms.Hierarchical_DRL.low_level_sac import LowLevelSAC


class HierarchicalAgent:
    """
    Hierarchical agent that coordinates high-level DQN and low-level SAC.

    High-level: Selects offloading target (discrete)
    Low-level: Determines resource allocation (continuous)
    """

    def __init__(self,
                 high_level_state_dim: int,
                 low_level_state_dim: int,
                 action_dim_high: int,
                 action_dim_low: int,
                 high_level_config: Dict[str, Any],
                 low_level_config: Dict[str, Any],
                 intrinsic_reward_weight: float = 0.1,
                 high_level_update_freq: int = 1,
                 device: str = 'cpu'):
        """
        Initialize hierarchical agent.

        Args:
            high_level_state_dim: State dimension for high-level DQN
            low_level_state_dim: State dimension for low-level SAC
            action_dim_high: Number of discrete offloading targets
            action_dim_low: Dimension of continuous resource allocation
            high_level_config: Configuration for high-level DQN
            low_level_config: Configuration for low-level SAC
            intrinsic_reward_weight: Weight for intrinsic rewards in low-level
            high_level_update_freq: Update high-level every N low-level steps
            device: Device to run on
        """
        self.device = device
        self.intrinsic_reward_weight = intrinsic_reward_weight
        self.high_level_update_freq = high_level_update_freq

        # Initialize high-level DQN
        self.high_level = HighLevelDQN(
            state_dim=high_level_state_dim,
            action_dim=action_dim_high,
            **high_level_config,
            device=device
        )

        # Initialize low-level SAC
        self.low_level = LowLevelSAC(
            state_dim=low_level_state_dim,
            action_dim=action_dim_low,
            **low_level_config,
            device=device
        )

        # Tracking variables
        self.current_high_level_action = None
        self.high_level_step_count = 0
        self.total_step_count = 0

        # Episode tracking
        self.episode_high_level_states = []
        self.episode_high_level_actions = []
        self.episode_high_level_rewards = []

    def select_action(self, high_level_state: np.ndarray, low_level_state: np.ndarray,
                     deterministic: bool = False) -> Tuple[int, np.ndarray]:
        """
        Select hierarchical action.

        Args:
            high_level_state: State for high-level decision
            low_level_state: State for low-level decision
            deterministic: If True, select greedy actions

        Returns:
            Tuple of (offloading_target, resource_allocation)
        """
        # High-level: Select offloading target
        if self.current_high_level_action is None or \
           self.high_level_step_count >= self.high_level_update_freq:
            # Make new high-level decision
            self.current_high_level_action = self.high_level.select_action(
                high_level_state, deterministic=deterministic
            )
            self.high_level_step_count = 0

            # Store high-level state and action for later
            self.episode_high_level_states.append(high_level_state)
            self.episode_high_level_actions.append(self.current_high_level_action)

        # Low-level: Select resource allocation given offloading target
        low_level_action = self.low_level.select_action(
            low_level_state, deterministic=deterministic
        )

        self.high_level_step_count += 1
        self.total_step_count += 1

        return self.current_high_level_action, low_level_action

    def update(self, high_level_state: np.ndarray, high_level_action: int,
              high_level_reward: float, high_level_next_state: np.ndarray,
              low_level_state: np.ndarray, low_level_action: np.ndarray,
              low_level_reward: float, low_level_next_state: np.ndarray,
              done: bool) -> Dict[str, float]:
        """
        Update both high-level and low-level agents.

        Args:
            high_level_state: High-level state
            high_level_action: High-level action
            high_level_reward: Environment reward for high-level
            high_level_next_state: Next high-level state
            low_level_state: Low-level state
            low_level_action: Low-level action
            low_level_reward: Environment reward for low-level
            low_level_next_state: Next low-level state
            done: Episode termination flag

        Returns:
            Dictionary of training metrics
        """
        metrics = {}

        # Store transition for high-level
        self.high_level.store_transition(
            high_level_state, high_level_action, high_level_reward,
            high_level_next_state, done
        )

        # Compute intrinsic reward for low-level
        # Encourage low-level to efficiently achieve high-level goal
        intrinsic_reward = self._compute_intrinsic_reward(
            high_level_action, low_level_action, low_level_reward
        )
        total_low_level_reward = low_level_reward + \
                                self.intrinsic_reward_weight * intrinsic_reward

        # Store transition for low-level
        self.low_level.store_transition(
            low_level_state, low_level_action, total_low_level_reward,
            low_level_next_state, done
        )

        # Update high-level DQN
        high_metrics = self.high_level.update()
        metrics.update(high_metrics)

        # Update low-level SAC
        low_metrics = self.low_level.update()
        metrics.update(low_metrics)

        # Store high-level reward for episode tracking
        if len(self.episode_high_level_rewards) < len(self.episode_high_level_actions):
            self.episode_high_level_rewards.append(high_level_reward)

        return metrics

    def _compute_intrinsic_reward(self, high_level_action: int,
                                 low_level_action: np.ndarray,
                                 env_reward: float) -> float:
        """
        Compute intrinsic reward for low-level agent.

        Encourages low-level to efficiently achieve high-level goals.

        Args:
            high_level_action: Selected offloading target
            low_level_action: Resource allocation
            env_reward: Environment reward

        Returns:
            Intrinsic reward
        """
        # Reward for efficient resource allocation
        # Penalize extreme allocations (encourage balanced use)
        resource_efficiency = -np.abs(low_level_action - 0.5).mean()

        # Reward for consistency with high-level goal
        # This can be customized based on domain knowledge
        goal_consistency = 0.0

        # Combine intrinsic rewards
        intrinsic = resource_efficiency + goal_consistency

        return intrinsic

    def reset_episode(self) -> None:
        """Reset episode-level tracking variables."""
        self.current_high_level_action = None
        self.high_level_step_count = 0

        self.episode_high_level_states = []
        self.episode_high_level_actions = []
        self.episode_high_level_rewards = []

        self.high_level.reset_episode()

    def save(self, path_prefix: str) -> None:
        """
        Save both high-level and low-level models.

        Args:
            path_prefix: Prefix for save paths
        """
        self.high_level.save(f"{path_prefix}_high_level.pt")
        self.low_level.save(f"{path_prefix}_low_level.pt")

    def load(self, path_prefix: str) -> None:
        """
        Load both high-level and low-level models.

        Args:
            path_prefix: Prefix for load paths
        """
        self.high_level.load(f"{path_prefix}_high_level.pt")
        self.low_level.load(f"{path_prefix}_low_level.pt")

    def get_high_level_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values from high-level agent."""
        return self.high_level.get_q_values(state)

    def set_train_mode(self, mode: bool = True) -> None:
        """Set training mode for both agents."""
        if mode:
            self.high_level.q_network.train()
            self.low_level.actor.train()
            self.low_level.critic.train()
        else:
            self.high_level.q_network.eval()
            self.low_level.actor.eval()
            self.low_level.critic.eval()

    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        Get summary metrics for the hierarchical agent.

        Returns:
            Dictionary of summary metrics
        """
        return {
            'high_level_epsilon': self.high_level.epsilon,
            'high_level_buffer_size': len(self.high_level.replay_buffer),
            'low_level_alpha': self.low_level.alpha.item(),
            'low_level_buffer_size': len(self.low_level.replay_buffer),
            'total_steps': self.total_step_count,
        }
