"""
Multi-Agent Reinforcement Learning Environment
Supports both vehicle and edge agents in a vehicular edge computing scenario
"""

import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Tuple, Dict, List, Optional, Any
from gymnasium import spaces

from Environment.rl_env_base import VECRLEnvBase
from Environment.env_profile import env_profile
from Environment.env import env
from Strategy.strategy import action


class MultiAgentRLEnv(VECRLEnvBase):
    """
    Multi-agent environment for MADDPG.

    Agents:
    - Vehicle agents (dynamic): Make offloading decisions
    - Edge agents (fixed): Manage resources and pricing
    """

    def __init__(self, profile: env_profile, **kwargs):
        """Initialize multi-agent environment."""
        super().__init__(profile, **kwargs)

        self.vehicle_agent_ids = []
        self.edge_agent_ids = [f'edge_{i}' for i in range(profile.get_edge_num())]

    def _create_observation_space(self) -> spaces.Dict:
        """
        Create observation space for all agents.

        Returns:
            Dictionary space with observations for each agent type
        """
        # Vehicle observation space
        vehicle_obs_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32
        )

        # Edge observation space
        edge_obs_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32
        )

        return spaces.Dict({
            'vehicle': vehicle_obs_space,
            'edge': edge_obs_space,
        })

    def _create_action_space(self) -> spaces.Dict:
        """
        Create action space for all agents.

        Returns:
            Dictionary space with actions for each agent type
        """
        # Vehicle action space: [offload_to_vehicle, offload_to_edge, offload_to_cloud, resource_request]
        vehicle_action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Edge action space: [accept_threshold, allocation_strategy, pricing_factor]
        edge_action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        return spaces.Dict({
            'vehicle': vehicle_action_space,
            'edge': edge_action_space,
        })

    def _get_observation(self) -> Dict[str, Dict[int, np.ndarray]]:
        """
        Get observations for all agents.

        Returns:
            Dictionary mapping agent type to dict of {agent_id: observation}
        """
        observations = {
            'vehicle': {},
            'edge': {}
        }

        # Get vehicle observations
        client_vehicles = self.env.get_client_vehicles()
        for i, vehicle in enumerate(client_vehicles):
            agent_id = i
            obs = self._get_vehicle_observation(vehicle, i)
            observations['vehicle'][agent_id] = obs

        # Update vehicle agent IDs
        self.vehicle_agent_ids = list(range(len(client_vehicles)))

        # Get edge observations
        edge_nodes = self.env.get_edge_nodes()
        for i, edge in enumerate(edge_nodes):
            agent_id = f'edge_{i}'
            obs = self._get_edge_observation(edge, i)
            observations['edge'][agent_id] = obs

        return observations

    def _get_vehicle_observation(self, vehicle, vehicle_idx: int) -> np.ndarray:
        """Get observation for a vehicle agent."""
        now = self.env.get_now()
        mobility = vehicle.get_mobility(now)

        # Safe access to time-indexed values with boundary check
        max_time = self.profile.get_slot_length()
        safe_now = min(now, max_time - 1) if max_time > 0 else 0

        # Vehicle state
        obs = [
            mobility.get_x() / 1000.0,
            mobility.get_y() / 1000.0,
            mobility.get_speed() / 30.0,
            mobility.get_direction() / 360.0,
            vehicle.get_computing_capability() / 10.0,
            vehicle.get_storage_capability() / 1000.0,
            vehicle.get_available_computing_capability(safe_now) / vehicle.get_computing_capability(),
            vehicle.get_available_storage_capability(safe_now) / vehicle.get_storage_capability(),
            len(vehicle.get_tasks_by_time(now)) / 10.0,
            0.5,  # Placeholder: task urgency
            0.5,  # Placeholder: avg channel to vehicles
            0.5,  # Placeholder: avg channel to edges
            500.0 / 1000.0,  # Placeholder: avg distance to edges
            len(self.env.get_server_vehicles()) / 100.0,
            500.0 / 1000.0,  # Placeholder: nearest edge distance
            0.5,  # Placeholder: nearest edge load
        ]

        return np.array(obs, dtype=np.float32)

    def _get_edge_observation(self, edge, edge_idx: int) -> np.ndarray:
        """Get observation for an edge agent."""
        now = self.env.get_now()

        # Safe access to time-indexed values with boundary check
        max_time = self.profile.get_slot_length()
        safe_now = min(now, max_time - 1) if max_time > 0 else 0

        obs = [
            edge.get_mobility().get_x() / 1000.0,
            edge.get_mobility().get_y() / 1000.0,
            edge.get_computing_capability() / 100.0,
            edge.get_storage_capability() / 10000.0,
            edge.get_available_computing_capability(safe_now) / edge.get_computing_capability(),
            edge.get_available_storage_capability(safe_now) / edge.get_storage_capability(),
            0.5,  # Placeholder: current load
            0.0,  # Placeholder: task queue length
            0.0,  # Placeholder: avg waiting time
            len(self.env.get_client_vehicles()) / 50.0,
            0.5,  # Placeholder: incoming task rate
            0.5,  # Placeholder: avg task complexity
        ]

        return np.array(obs, dtype=np.float32)

    def _action_to_env_action(self, actions: Dict[str, Dict]) -> action:
        """
        Convert multi-agent actions to environment action.

        Args:
            actions: Dictionary of {agent_type: {agent_id: action}}

        Returns:
            Environment action object
        """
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

        # Process vehicle actions
        vehicle_actions = actions.get('vehicle', {})
        for vehicle_idx, vehicle_action in vehicle_actions.items():
            if vehicle_idx < client_vehicle_num:
                # Parse vehicle action
                # [offload_to_vehicle, offload_to_edge, offload_to_cloud, resource_request]
                offload_probs = self._softmax(vehicle_action[:3])

                # Determine offloading target
                target = np.argmax(offload_probs)
                resource_request = (vehicle_action[3] + 1) / 2  # Map to [0, 1]

                # Set offloading decision
                offloading_decision = np.zeros(1 + server_vehicle_num + edge_node_num + cloud_node_num)
                if target == 0:  # To vehicles
                    if server_vehicle_num > 0:
                        offloading_decision[1] = 1  # First server vehicle
                    else:
                        offloading_decision[0] = 1  # Local
                elif target == 1:  # To edges
                    if edge_node_num > 0:
                        offloading_decision[1 + server_vehicle_num] = 1  # First edge
                    else:
                        offloading_decision[0] = 1  # Local
                else:  # To cloud
                    offloading_decision[-1] = 1

                env_action.set_offloading_decision_of_vehicle(vehicle_idx, offloading_decision)

                # Set resource decision
                resource_decision = np.zeros(1 + server_vehicle_num + edge_node_num + cloud_node_num)
                resource_decision[np.argmax(offloading_decision)] = resource_request
                env_action.set_computing_resource_decision_of_vehicle(vehicle_idx, resource_decision)

        return env_action

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def step(self, actions: Dict[str, Dict]) -> Tuple[Dict, Dict, bool, bool, Dict]:
        """
        Execute multi-agent step.

        Args:
            actions: Dictionary of {agent_type: {agent_id: action}}

        Returns:
            Tuple of (observations, rewards, terminated, truncated, info)
        """
        # Convert to environment action
        env_action = self._action_to_env_action(actions)

        # Execute in environment
        self.env.step(env_action)
        self.current_step += 1

        # Get new observations
        obs = self._get_observation()

        # Calculate rewards for each agent
        rewards = self._calculate_multi_agent_rewards(actions)

        # Check termination
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps

        # Get info
        info = self._get_multi_agent_info()

        return obs, rewards, terminated, truncated, info

    def _calculate_multi_agent_rewards(self, actions: Dict[str, Dict]) -> Dict[str, Dict[int, float]]:
        """
        Calculate rewards for all agents.

        Returns:
            Dictionary mapping agent type to dict of {agent_id: reward}
        """
        now = self.env.get_now() - 1 if self.env.get_now() > 0 else 0

        # Safe access to time-indexed values with boundary check
        max_time = self.profile.get_slot_length()
        safe_now = min(now, max_time - 1) if max_time > 0 else 0

        rewards = {
            'vehicle': {},
            'edge': {}
        }

        # Calculate success rate (used by both vehicle and edge rewards)
        task_num = self.env._task_num_at_time[now] if now >= 0 and now < len(self.env._task_num_at_time) else 1
        success_num = self.env._task_successfully_processed_num_at_time[now] if now >= 0 and now < len(self.env._task_successfully_processed_num_at_time) else 0
        success_rate = success_num / max(task_num, 1)

        # Vehicle rewards (individual task success)
        for vehicle_id in self.vehicle_agent_ids:
            # Individual reward based on overall success
            reward = 2.0 * success_rate - 0.5  # Center around 0
            rewards['vehicle'][vehicle_id] = float(reward)

        # Edge rewards (utilization + revenue)
        for i, edge_id in enumerate(self.edge_agent_ids):
            # Reward based on resource utilization
            edge = self.env.get_edge_nodes()[i]
            utilization = 1.0 - (edge.get_available_computing_capability(safe_now) /
                                edge.get_computing_capability())
            reward = 0.5 * utilization + 0.3 * success_rate
            rewards['edge'][edge_id] = float(reward)

        return rewards

    def _get_multi_agent_info(self) -> Dict[str, Any]:
        """Get info for all agents."""
        now = self.env.get_now() - 1 if self.env.get_now() > 0 else 0

        return {
            'step': self.current_step,
            'num_vehicles': len(self.vehicle_agent_ids),
            'num_edges': len(self.edge_agent_ids),
            'task_num': self.env._task_num_at_time[now] if now >= 0 else 0,
            'success_num': self.env._task_successfully_processed_num_at_time[now] if now >= 0 else 0,
        }

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        """Reset environment and return initial observations."""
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

        multi_agent_obs = self._get_observation()
        info = self._get_multi_agent_info()

        return multi_agent_obs, info
