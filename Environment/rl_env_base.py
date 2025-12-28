"""
Reinforcement Learning Environment Base Class
Wraps the existing vehicular edge computing environment with Gym-like interface
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Tuple, Dict, List, Any, Optional
from abc import ABC, abstractmethod
import gymnasium as gym
from gymnasium import spaces

from Environment.env import env
from Environment.env_profile import env_profile
from Strategy.strategy import action
from Objects.vehicle_object import vehicle
from Objects.edge_node_object import edge_node
from Objects.cloud_server_object import cloud_server
from Objects.task_object import task
from Utilities.conversion import cover_GHz_to_Hz, cover_MB_to_bit


class VECRLEnvBase(ABC):
    """
    Base class for RL environments in vehicular edge computing.
    Provides Gym-like interface for the existing simulation environment.
    """

    def __init__(self, profile: env_profile, normalize_obs: bool = True,
                 normalize_reward: bool = True, **kwargs):
        """
        Initialize RL environment.

        Args:
            profile: Environment profile
            normalize_obs: Whether to normalize observations
            normalize_reward: Whether to normalize rewards
        """
        self.profile = profile
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward

        # Initialize the base environment
        self.env = env(
            profile=profile,
            task_seeds=kwargs.get('task_seeds'),
            vehicle_seeds=kwargs.get('vehicle_seeds'),
            edge_seeds=kwargs.get('edge_seeds'),
            cloud_seed=kwargs.get('cloud_seed'),
        )

        # RL-specific attributes
        self.current_step = 0
        self.max_steps = profile.get_slot_length()
        self.episode_reward = 0.0
        self.episode_metrics = {
            'task_success_rate': 0.0,
            'avg_latency': 0.0,
            'resource_utilization': 0.0,
        }

        # Define observation and action spaces
        self.observation_space = self._create_observation_space()
        self.action_space = self._create_action_space()

        # Normalization statistics
        if normalize_obs:
            self.obs_mean = None
            self.obs_std = None
        if normalize_reward:
            self.reward_mean = 0.0
            self.reward_std = 1.0

    @abstractmethod
    def _create_observation_space(self) -> spaces.Space:
        """Create the observation space. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _create_action_space(self) -> spaces.Space:
        """Create the action space. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation from environment.
        Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def _action_to_env_action(self, rl_action: np.ndarray) -> action:
        """
        Convert RL action to environment action.
        Must be implemented by subclasses.
        """
        pass

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment.

        Args:
            seed: Random seed

        Returns:
            Tuple of (observation, info)
        """
        # Reset the underlying environment
        self.env = env(
            profile=self.profile,
            task_seeds=self.profile.get_task_seeds() if seed is None else [seed],
            vehicle_seeds=self.profile.get_vehicle_seeds(),
            edge_seeds=self.profile.get_edge_seeds(),
            cloud_seed=self.profile.get_cloud_seed(),
        )

        self.current_step = 0
        self.episode_reward = 0.0
        self.episode_metrics = {
            'task_success_rate': 0.0,
            'avg_latency': 0.0,
            'resource_utilization': 0.0,
        }

        obs = self._get_observation()

        if self.normalize_obs:
            obs = self._normalize_observation(obs)

        info = self._get_info()
        return obs, info

    def step(self, rl_action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            rl_action: Action from RL agent

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Convert RL action to environment action
        env_action = self._action_to_env_action(rl_action)

        # Execute action in environment
        self.env.step(env_action)
        self.current_step += 1

        # Get new observation
        obs = self._get_observation()
        if self.normalize_obs:
            obs = self._normalize_observation(obs)

        # Calculate reward
        reward = self._calculate_reward(env_action)
        if self.normalize_reward:
            reward = self._normalize_reward(reward)

        self.episode_reward += reward

        # Check if episode is done
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps

        # Get info
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def _calculate_reward(self, env_action: action) -> float:
        """
        Calculate reward based on current state.

        Reward components:
        1. Task success rate (primary)
        2. Average processing time (latency)
        3. Resource utilization efficiency
        4. Penalties for failures
        """
        now = self.env.get_now() - 1  # Previous time step

        # Get metrics from environment
        task_num = self.env._task_num_at_time[now] if now >= 0 else 1
        success_num = self.env._task_successfully_processed_num_at_time[now] if now >= 0 else 0

        # Task success reward (0 to 1)
        success_rate = success_num / task_num if task_num > 0 else 0.0
        reward_success = success_rate

        # Latency penalty (-1 to 0)
        avg_latency = self.env._average_processing_time_at_time[now] if now >= 0 else 0.0
        max_latency = self.profile.get_max_deadline_of_tasks()
        latency_penalty = -min(avg_latency / max_latency, 1.0)

        # Resource utilization reward (0 to 0.5)
        # Encourage efficient use of resources
        avg_computing = self.env._average_computing_capability_at_time[now] if now >= 0 else 0.0
        avg_storage = self.env._average_storage_capability_at_time[now] if now >= 0 else 0.0

        # Normalize by typical resource levels
        max_computing = self.profile.get_max_computing_capability_of_edges()
        max_storage = self.profile.get_max_storage_capability_of_edges()

        resource_efficiency = 0.5 * (
            (avg_computing / max_computing if max_computing > 0 else 0) +
            (avg_storage / max_storage if max_storage > 0 else 0)
        )

        # Combined reward with weights
        reward = (
            2.0 * reward_success +  # Success is most important
            0.5 * latency_penalty +  # Penalize high latency
            0.3 * resource_efficiency  # Encourage efficient resource use
        )

        return reward

    def _is_terminated(self) -> bool:
        """
        Check if episode should terminate early.

        Can be overridden by subclasses for custom termination conditions.
        """
        return False  # Default: only end when max_steps reached

    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the current state."""
        now = self.env.get_now() - 1 if self.env.get_now() > 0 else 0

        return {
            'step': self.current_step,
            'episode_reward': self.episode_reward,
            'client_vehicles': len(self.env.get_client_vehicles()),
            'server_vehicles': len(self.env.get_server_vehicles()),
            'task_num': self.env._task_num_at_time[now] if now >= 0 else 0,
            'success_num': self.env._task_successfully_processed_num_at_time[now] if now >= 0 else 0,
        }

    def _normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics."""
        if self.obs_mean is None:
            # Initialize with first observation
            self.obs_mean = obs.copy()
            self.obs_std = np.ones_like(obs)
        else:
            # Update running statistics
            self.obs_mean = 0.99 * self.obs_mean + 0.01 * obs
            self.obs_std = 0.99 * self.obs_std + 0.01 * np.abs(obs - self.obs_mean)

        # Normalize
        normalized = (obs - self.obs_mean) / (self.obs_std + 1e-8)
        return np.clip(normalized, -10, 10)

    def _normalize_reward(self, reward: float) -> float:
        """Normalize reward using running statistics."""
        self.reward_mean = 0.99 * self.reward_mean + 0.01 * reward
        self.reward_std = 0.99 * self.reward_std + 0.01 * abs(reward - self.reward_mean)

        normalized = (reward - self.reward_mean) / (self.reward_std + 1e-8)
        return np.clip(normalized, -10, 10)

    def get_state_features(self) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive state features from environment.

        Returns:
            Dictionary of feature arrays:
            - vehicle_features: [num_vehicles, feature_dim]
            - edge_features: [num_edges, feature_dim]
            - task_features: [num_tasks, feature_dim]
            - global_features: [global_feature_dim]
        """
        client_vehicles = self.env.get_client_vehicles()
        server_vehicles = self.env.get_server_vehicles()
        edge_nodes = self.env.get_edge_nodes()
        cloud = self.env.get_cloud()
        tasks = self.env.get_tasks()
        now = self.env.get_now()

        # Safe access to time-indexed values with boundary check
        max_time = self.profile.get_slot_length()
        safe_now = min(now, max_time - 1) if max_time > 0 else 0

        # Vehicle features
        vehicle_features = []
        for v in client_vehicles:
            mobility = v.get_mobility(now)
            features = [
                mobility.get_x() / 1000.0,  # Normalize position
                mobility.get_y() / 1000.0,
                mobility.get_speed() / 30.0,  # Normalize by typical speed
                mobility.get_direction() / 360.0,
                v.get_available_computing_capability(safe_now) / v.get_computing_capability(),
                v.get_available_storage_capability(safe_now) / v.get_storage_capability(),
                v.get_transmission_power() / 100.0,  # Normalize power
                len(v.get_tasks_by_time(now)) / 10.0,  # Normalize task count
            ]
            vehicle_features.append(features)

        # Edge features
        edge_features = []
        for e in edge_nodes:
            features = [
                e.get_mobility().get_x() / 1000.0,
                e.get_mobility().get_y() / 1000.0,
                e.get_available_computing_capability(safe_now) / e.get_computing_capability(),
                e.get_available_storage_capability(safe_now) / e.get_storage_capability(),
            ]
            edge_features.append(features)

        # Global features
        global_features = [
            len(client_vehicles) / 100.0,  # Normalize by typical number
            len(server_vehicles) / 100.0,
            len(edge_nodes) / 10.0,
            now / self.max_steps,  # Time progress
            cloud.get_available_computing_capability(safe_now) / cloud.get_computing_capability(),
            cloud.get_available_storage_capability(safe_now) / cloud.get_storage_capability(),
        ]

        return {
            'vehicle_features': np.array(vehicle_features, dtype=np.float32),
            'edge_features': np.array(edge_features, dtype=np.float32),
            'global_features': np.array(global_features, dtype=np.float32),
        }

    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render the environment (optional)."""
        if mode == 'human':
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Episode Reward: {self.episode_reward:.2f}")
            info = self._get_info()
            print(f"Client Vehicles: {info['client_vehicles']}")
            print(f"Tasks: {info['task_num']}, Success: {info['success_num']}")
        return None

    def close(self) -> None:
        """Close the environment."""
        pass
