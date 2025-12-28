"""
Hierarchical DRL Environment for Vehicular Edge Computing
Specialized environment that splits state space for high-level and low-level agents
"""

import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Tuple, Dict, Optional
from gymnasium import spaces

from Environment.rl_env_base import VECRLEnvBase
from Environment.env_profile import env_profile
from Environment.env import env
from Strategy.strategy import action


class HDRLEnv(VECRLEnvBase):
    """
    Hierarchical DRL environment with separate state spaces for DQN and SAC.

    High-level state (DQN): Global aggregated features
    Low-level state (SAC): Detailed local features + high-level decision
    """

    def __init__(self, profile: env_profile, **kwargs):
        """Initialize Hierarchical DRL environment."""
        super().__init__(profile, **kwargs)

        # Track current high-level action
        self.current_high_level_action = None

    def _create_observation_space(self) -> spaces.Dict:
        """
        Create observation space dictionary with separate spaces for high and low level.

        Returns:
            Dictionary space with 'high_level' and 'low_level' keys
        """
        # High-level observation: Global aggregated features
        # [num_clients, num_servers, num_edges, time_progress,
        #  avg_vehicle_computing, avg_vehicle_storage, avg_edge_computing, avg_edge_storage,
        #  cloud_computing, cloud_storage, avg_channel_quality, avg_task_urgency]
        high_level_dim = 12

        # Low-level observation: Detailed features + high-level decision
        # [high_level_action_onehot (action_space_size),
        #  target_node_computing, target_node_storage, target_node_distance,
        #  task_data_size, task_computing, task_deadline,
        #  channel_quality, available_bandwidth]
        action_space_size = 1 + self.profile.get_vehicle_num() + \
                           self.profile.get_edge_num() + 1
        low_level_dim = action_space_size + 8

        return spaces.Dict({
            'high_level': spaces.Box(
                low=-np.inf, high=np.inf, shape=(high_level_dim,), dtype=np.float32
            ),
            'low_level': spaces.Box(
                low=-np.inf, high=np.inf, shape=(low_level_dim,), dtype=np.float32
            )
        })

    def _create_action_space(self) -> spaces.Dict:
        """
        Create action space dictionary.

        Returns:
            Dictionary space with 'high_level' (discrete) and 'low_level' (continuous)
        """
        # High-level: Discrete action (offloading target selection)
        # 0: local, 1~N: server vehicles, N+1~M: edges, M+1: cloud
        num_actions = 1 + self.profile.get_vehicle_num() + \
                     self.profile.get_edge_num() + 1

        # Low-level: Continuous action (resource allocation ratio)
        return spaces.Dict({
            'high_level': spaces.Discrete(num_actions),
            'low_level': spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )
        })

    def _get_observation(self) -> Dict[str, np.ndarray]:
        """
        Get current observation split for high-level and low-level.

        Returns:
            Dictionary with 'high_level' and 'low_level' observations
        """
        features = self.get_state_features()

        # High-level observation (global aggregated features)
        high_level_obs = self._get_high_level_state(features)

        # Low-level observation (detailed features)
        low_level_obs = self._get_low_level_state(features)

        return {
            'high_level': high_level_obs,
            'low_level': low_level_obs
        }

    def _get_high_level_state(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract high-level state (global aggregated features).

        Args:
            features: Dictionary of state features

        Returns:
            High-level state array
        """
        vehicle_features = features['vehicle_features']
        edge_features = features['edge_features']
        global_features = features['global_features']

        # Aggregate vehicle features
        if len(vehicle_features) > 0:
            avg_vehicle_computing = np.mean(vehicle_features[:, 4])  # Normalized computing
            avg_vehicle_storage = np.mean(vehicle_features[:, 5])    # Normalized storage
            avg_vehicle_tasks = np.mean(vehicle_features[:, 7])      # Task count
        else:
            avg_vehicle_computing = 0.0
            avg_vehicle_storage = 0.0
            avg_vehicle_tasks = 0.0

        # Aggregate edge features
        if len(edge_features) > 0:
            avg_edge_computing = np.mean(edge_features[:, 2])   # Normalized computing
            avg_edge_storage = np.mean(edge_features[:, 3])     # Normalized storage
        else:
            avg_edge_computing = 0.0
            avg_edge_storage = 0.0

        # Combine into high-level state
        high_level_state = np.array([
            global_features[0],          # num_clients / 100
            global_features[1],          # num_servers / 100
            global_features[2],          # num_edges / 10
            global_features[3],          # time_progress
            avg_vehicle_computing,
            avg_vehicle_storage,
            avg_edge_computing,
            avg_edge_storage,
            global_features[4],          # cloud_computing
            global_features[5],          # cloud_storage
            avg_vehicle_tasks,           # avg task urgency
            0.0,                         # placeholder for channel quality
        ], dtype=np.float32)

        return high_level_state

    def _get_low_level_state(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract low-level state (detailed features + high-level decision).

        Args:
            features: Dictionary of state features

        Returns:
            Low-level state array
        """
        # One-hot encoding of high-level action
        action_space_size = 1 + self.profile.get_vehicle_num() + \
                           self.profile.get_edge_num() + 1

        if self.current_high_level_action is not None:
            high_level_onehot = np.zeros(action_space_size, dtype=np.float32)
            high_level_onehot[self.current_high_level_action] = 1.0
        else:
            # No high-level action yet, use zeros
            high_level_onehot = np.zeros(action_space_size, dtype=np.float32)

        # Get target node features based on high-level action
        if self.current_high_level_action is not None:
            target_features = self._get_target_node_features(
                self.current_high_level_action, features
            )
        else:
            # Default features
            target_features = np.zeros(4, dtype=np.float32)

        # Task features (use average of current tasks)
        client_vehicles = self.env.get_client_vehicles()
        now = self.env.get_now()

        # Safe access to time-indexed values with boundary check
        max_time = self.profile.get_slot_length()
        safe_now = min(now, max_time - 1) if max_time > 0 else 0

        total_data_size = 0.0
        total_computing = 0.0
        total_deadline = 0.0
        task_count = 0

        for vehicle in client_vehicles:
            tasks = vehicle.get_tasks_by_time(safe_now)
            for task_tuple in tasks:
                task = self.env.get_tasks()[task_tuple[1]]
                total_data_size += task.get_input_data_size()
                total_computing += task.get_cqu_cycles()
                total_deadline += task.get_deadline()
                task_count += 1

        if task_count > 0:
            avg_data_size = total_data_size / task_count / 100.0  # Normalize
            avg_computing = total_computing / task_count / 10.0   # Normalize
            avg_deadline = total_deadline / task_count / 10.0     # Normalize
        else:
            avg_data_size = 0.0
            avg_computing = 0.0
            avg_deadline = 3.0  # Default deadline

        task_features = np.array([
            avg_data_size,
            avg_computing,
            avg_deadline,
            0.5,  # placeholder for channel quality
        ], dtype=np.float32)

        # Combine into low-level state
        low_level_state = np.concatenate([
            high_level_onehot,
            target_features,
            task_features
        ])

        return low_level_state

    def _get_target_node_features(self, high_level_action: int,
                                  features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Get features of the target node selected by high-level action.

        Args:
            high_level_action: Selected offloading target
            features: Dictionary of state features

        Returns:
            Target node features [computing, storage, distance, bandwidth]
        """
        num_servers = len(features['vehicle_features'])
        num_edges = len(features['edge_features'])

        if high_level_action == 0:
            # Local processing - use client vehicle's own resources
            if len(features['vehicle_features']) > 0:
                return features['vehicle_features'][0, [4, 5, 0, 0]]  # computing, storage, x, y
            return np.zeros(4, dtype=np.float32)

        elif 1 <= high_level_action <= num_servers:
            # Server vehicle
            idx = high_level_action - 1
            if idx < len(features['vehicle_features']):
                return features['vehicle_features'][idx, [4, 5, 0, 1]]
            return np.zeros(4, dtype=np.float32)

        elif high_level_action <= num_servers + num_edges:
            # Edge node
            idx = high_level_action - num_servers - 1
            if idx < len(features['edge_features']):
                return features['edge_features'][idx, [2, 3, 0, 1]]
            return np.zeros(4, dtype=np.float32)

        else:
            # Cloud
            return np.array([
                features['global_features'][4],  # cloud computing
                features['global_features'][5],  # cloud storage
                100.0,  # Large distance
                1.0,    # High bandwidth
            ], dtype=np.float32)

    def _action_to_env_action(self, rl_action: Dict[str, np.ndarray]) -> action:
        """
        Convert hierarchical RL action to environment action.

        Args:
            rl_action: Dictionary with 'high_level' (int) and 'low_level' (array)

        Returns:
            Environment action object
        """
        high_level_action = int(rl_action['high_level'])
        
        # SAC outputs actions in [-1, 1] via tanh, need to map to [0, 1]
        raw_low_level_action = float(rl_action['low_level'][0])
        low_level_action = (raw_low_level_action + 1.0) / 2.0  # Map [-1, 1] to [0, 1]
        low_level_action = np.clip(low_level_action, 0.0, 1.0)  # Safety clip

        # Store current high-level action for next low-level state
        self.current_high_level_action = high_level_action

        # Create action object
        client_vehicle_num = len(self.env.get_client_vehicles())
        server_vehicle_num = len(self.env.get_server_vehicles())
        edge_node_num = len(self.env.get_edge_nodes())
        cloud_node_num = 1

        env_action = action(
            client_vehicle_number=client_vehicle_num,
            server_vehicle_number=server_vehicle_num,
            edge_node_number=edge_node_num,
            cloud_node_number=cloud_node_num
        )

        # Map high-level action to actual offloading target
        # 0: local, 1~N: server vehicles, N+1~M: edges, M+1: cloud
        actual_action_space_size = 1 + server_vehicle_num + edge_node_num + 1

        # Clip high-level action to valid range if needed
        if high_level_action >= actual_action_space_size:
            # Map to a valid action (distribute across available targets)
            if actual_action_space_size > 1:
                high_level_action = high_level_action % actual_action_space_size
            else:
                high_level_action = 0  # Default to local processing

        # Set offloading and resource decisions for all client vehicles
        # For simplicity, apply same decision to all clients
        # In practice, you might want to handle each client separately
        for client_idx in range(client_vehicle_num):
            # Set offloading decision based on high-level action
            offloading_decision = np.zeros(1 + server_vehicle_num + edge_node_num + cloud_node_num)
            offloading_decision[high_level_action] = 1

            env_action.set_offloading_decision_of_vehicle(client_idx, offloading_decision)

            # Set resource allocation based on low-level action
            resource_decision = np.zeros(1 + server_vehicle_num + edge_node_num + cloud_node_num)
            resource_decision[high_level_action] = low_level_action

            env_action.set_computing_resource_decision_of_vehicle(client_idx, resource_decision)

        return env_action

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset environment and return initial observation."""
        self.current_high_level_action = None

        # Reset the underlying environment (skip base class to avoid normalization issues)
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
        info = self._get_info()

        return obs, info

    def step(self, rl_action: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            rl_action: Dictionary with 'high_level' (int) and 'low_level' (array)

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

        # Calculate reward
        reward = self._calculate_reward(env_action)
        self.episode_reward += reward

        # Check if episode is done
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps

        # Get info
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def _get_info(self) -> Dict:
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

    def _is_terminated(self) -> bool:
        """Check if episode should terminate early."""
        return False  # Default: only end when max_steps reached
