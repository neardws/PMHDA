"""
Vehicle Agent for Multi-Agent DDPG
Specialized agent for vehicle task offloading decisions
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Dict, Any

from Algorithms.Multi_Agent_DDPG.ddpg_agent import DDPGAgent


class VehicleAgent(DDPGAgent):
    """
    Vehicle agent that decides task offloading strategy.

    State: [position, velocity, computing_capability, storage_capability,
            task_queue, channel_quality_to_edges, distances_to_edges, ...]

    Action: [offload_to_vehicle_ratio, offload_to_edge_ratio,
             offload_to_cloud_ratio, resource_request_level]
    """

    def __init__(self,
                 agent_id: int,
                 state_dim: int = 16,
                 action_dim: int = 4,
                 **kwargs):
        """
        Initialize vehicle agent.

        Args:
            agent_id: Unique identifier for this vehicle
            state_dim: Dimension of vehicle's local observation
            action_dim: Dimension of vehicle's action
            **kwargs: Additional arguments for DDPGAgent
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            **kwargs
        )

        self.agent_id = agent_id
        self.agent_type = 'vehicle'

    def preprocess_state(self, raw_state: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess raw environment state to agent's observation.

        Args:
            raw_state: Dictionary containing vehicle's local observations

        Returns:
            Processed state array
        """
        # Extract relevant features for vehicle
        features = []

        # 1. Vehicle's own state (8 features)
        features.extend([
            raw_state.get('position_x', 0.0) / 1000.0,  # Normalized position
            raw_state.get('position_y', 0.0) / 1000.0,
            raw_state.get('velocity', 0.0) / 30.0,      # Normalized velocity
            raw_state.get('direction', 0.0) / 360.0,
            raw_state.get('computing_capability', 0.0),  # Already normalized 0-1
            raw_state.get('storage_capability', 0.0),
            raw_state.get('available_computing', 0.0),
            raw_state.get('available_storage', 0.0),
        ])

        # 2. Task queue information (2 features)
        features.extend([
            raw_state.get('task_queue_length', 0.0) / 10.0,  # Normalize
            raw_state.get('task_urgency', 0.0),  # Average deadline remaining
        ])

        # 3. Communication quality (3 features)
        features.extend([
            raw_state.get('avg_channel_to_vehicles', 0.0),
            raw_state.get('avg_channel_to_edges', 0.0),
            raw_state.get('avg_distance_to_edges', 0.0),
        ])

        # 4. Nearby resources (3 features)
        features.extend([
            raw_state.get('nearby_vehicles_count', 0.0) / 100.0,
            raw_state.get('nearest_edge_distance', 1000.0) / 1000.0,
            raw_state.get('nearest_edge_load', 0.5),  # Load level 0-1
        ])

        # Pad or truncate to state_dim
        state = np.array(features, dtype=np.float32)
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        return state

    def postprocess_action(self, action: np.ndarray) -> Dict[str, float]:
        """
        Convert network output to interpretable action.

        Args:
            action: Raw action from actor network [-1, 1]

        Returns:
            Dictionary of action components
        """
        # Action is in [-1, 1], convert to appropriate ranges

        # Offloading ratios (should sum to 1)
        # Use softmax to ensure they sum to 1
        offload_logits = action[:3]  # First 3 dimensions
        offload_probs = self._softmax(offload_logits)

        # Resource request level [0, 1]
        resource_request = (action[3] + 1) / 2  # Map [-1,1] to [0,1]

        return {
            'offload_to_vehicle': float(offload_probs[0]),
            'offload_to_edge': float(offload_probs[1]),
            'offload_to_cloud': float(offload_probs[2]),
            'resource_request': float(resource_request),
        }

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def compute_reward(self, info: Dict[str, Any]) -> float:
        """
        Compute reward for vehicle agent.

        Args:
            info: Environment info dictionary

        Returns:
            Reward value
        """
        # Success reward (most important)
        task_success = info.get('task_success', 0)
        task_total = info.get('task_total', 1)
        success_rate = task_success / max(task_total, 1)
        reward_success = 2.0 * success_rate

        # Latency penalty
        avg_latency = info.get('avg_latency', 0.0)
        max_latency = info.get('max_deadline', 10.0)
        latency_penalty = -0.5 * (avg_latency / max_latency)

        # Cost penalty (communication + computation)
        total_cost = info.get('total_cost', 0.0)
        cost_penalty = -0.1 * total_cost

        # Energy efficiency bonus (optional)
        energy_used = info.get('energy_used', 0.0)
        energy_penalty = -0.05 * energy_used

        total_reward = reward_success + latency_penalty + cost_penalty + energy_penalty

        return total_reward

    def get_agent_info(self) -> Dict[str, Any]:
        """Get agent information."""
        return {
            'agent_id': self.agent_id,
            'agent_type': self.agent_type,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'buffer_size': len(self.replay_buffer),
            'update_count': self.update_counter,
            'noise_level': self.current_noise_stddev,
        }
