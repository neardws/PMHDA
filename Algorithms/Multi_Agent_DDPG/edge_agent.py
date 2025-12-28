"""
Edge Agent for Multi-Agent DDPG
Specialized agent for edge node resource allocation and pricing decisions
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Dict, Any

from Algorithms.Multi_Agent_DDPG.ddpg_agent import DDPGAgent


class EdgeAgent(DDPGAgent):
    """
    Edge agent that manages resource allocation and pricing.

    State: [position, computing_capability, storage_capability,
            current_load, task_queue, connected_vehicles,
            resource_utilization, revenue, ...]

    Action: [accept_threshold, resource_allocation_strategy,
             pricing_factor]
    """

    def __init__(self,
                 agent_id: int,
                 state_dim: int = 12,
                 action_dim: int = 3,
                 **kwargs):
        """
        Initialize edge agent.

        Args:
            agent_id: Unique identifier for this edge node
            state_dim: Dimension of edge's local observation
            action_dim: Dimension of edge's action
            **kwargs: Additional arguments for DDPGAgent
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            **kwargs
        )

        self.agent_id = agent_id
        self.agent_type = 'edge'

    def preprocess_state(self, raw_state: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess raw environment state to agent's observation.

        Args:
            raw_state: Dictionary containing edge's local observations

        Returns:
            Processed state array
        """
        features = []

        # 1. Edge node's static information (2 features)
        features.extend([
            raw_state.get('position_x', 0.0) / 1000.0,
            raw_state.get('position_y', 0.0) / 1000.0,
        ])

        # 2. Resource state (4 features)
        features.extend([
            raw_state.get('computing_capability', 0.0),  # Total capacity (normalized)
            raw_state.get('storage_capability', 0.0),
            raw_state.get('available_computing', 0.0),   # Available (0-1)
            raw_state.get('available_storage', 0.0),
        ])

        # 3. Load and queue state (3 features)
        features.extend([
            raw_state.get('current_load', 0.0),          # Load level 0-1
            raw_state.get('task_queue_length', 0.0) / 20.0,
            raw_state.get('avg_task_waiting_time', 0.0) / 10.0,
        ])

        # 4. Connected vehicles and demand (3 features)
        features.extend([
            raw_state.get('connected_vehicles', 0.0) / 50.0,  # Normalize
            raw_state.get('incoming_task_rate', 0.0),
            raw_state.get('avg_task_complexity', 0.0),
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
        # Accept threshold [0, 1]
        # Higher threshold = more selective about accepting tasks
        accept_threshold = (action[0] + 1) / 2  # Map [-1,1] to [0,1]

        # Resource allocation strategy [0, 1]
        # 0 = conservative (reserve resources)
        # 1 = aggressive (allocate most resources)
        allocation_strategy = (action[1] + 1) / 2

        # Pricing factor [0.5, 2.0]
        # Multiplier for base pricing
        pricing_factor = 0.5 + 1.5 * (action[2] + 1) / 2  # Map [-1,1] to [0.5,2.0]

        return {
            'accept_threshold': float(accept_threshold),
            'allocation_strategy': float(allocation_strategy),
            'pricing_factor': float(pricing_factor),
        }

    def compute_reward(self, info: Dict[str, Any]) -> float:
        """
        Compute reward for edge agent.

        Args:
            info: Environment info dictionary

        Returns:
            Reward value
        """
        # Resource utilization reward
        utilization = info.get('resource_utilization', 0.0)
        # Target ~70-80% utilization (not too high, not too low)
        target_utilization = 0.75
        utilization_diff = abs(utilization - target_utilization)
        reward_utilization = 0.3 * (1.0 - utilization_diff)

        # Revenue reward
        revenue = info.get('revenue', 0.0)
        max_revenue = info.get('max_possible_revenue', 1.0)
        reward_revenue = 0.5 * (revenue / max(max_revenue, 1.0))

        # Load balance reward (penalize overload or underutilization)
        load = info.get('current_load', 0.5)
        if load > 0.9:
            # Overloaded
            balance_penalty = -0.3 * (load - 0.9)
        elif load < 0.3:
            # Underutilized
            balance_penalty = -0.1 * (0.3 - load)
        else:
            # Good balance
            balance_penalty = 0.2

        # Task completion reward
        completed_tasks = info.get('completed_tasks', 0)
        total_tasks = info.get('total_tasks', 1)
        completion_rate = completed_tasks / max(total_tasks, 1)
        reward_completion = 0.3 * completion_rate

        # Penalty for rejected tasks (if too selective)
        rejected_tasks = info.get('rejected_tasks', 0)
        if rejected_tasks > 0:
            rejection_penalty = -0.1 * (rejected_tasks / max(total_tasks, 1))
        else:
            rejection_penalty = 0.0

        total_reward = (reward_utilization + reward_revenue +
                       balance_penalty + reward_completion + rejection_penalty)

        return total_reward

    def should_accept_task(self, task_info: Dict[str, Any],
                          action: Dict[str, float]) -> bool:
        """
        Decide whether to accept a task based on agent's policy.

        Args:
            task_info: Information about the incoming task
            action: Current action from the policy

        Returns:
            True if task should be accepted
        """
        # Get task requirements
        task_computing = task_info.get('computing_requirement', 0.0)
        task_storage = task_info.get('storage_requirement', 0.0)
        task_urgency = task_info.get('urgency', 0.5)  # Higher = more urgent

        # Get current state
        available_computing = task_info.get('available_computing', 0.0)
        available_storage = task_info.get('available_storage', 0.0)
        current_load = task_info.get('current_load', 0.0)

        # Check if resources are sufficient
        has_resources = (task_computing <= available_computing and
                        task_storage <= available_storage)

        # Check against threshold
        # Lower threshold if urgent, higher if already loaded
        adjusted_threshold = action['accept_threshold']
        adjusted_threshold += (1.0 - task_urgency) * 0.2  # Less urgent = higher threshold
        adjusted_threshold += current_load * 0.3  # Higher load = higher threshold

        # Random acceptance based on threshold
        accept_prob = 1.0 - adjusted_threshold if has_resources else 0.0

        return np.random.random() < accept_prob

    def allocate_resources(self, task_info: Dict[str, Any],
                          action: Dict[str, float]) -> Dict[str, float]:
        """
        Determine resource allocation for a task.

        Args:
            task_info: Information about the task
            action: Current action from the policy

        Returns:
            Dictionary of allocated resources
        """
        strategy = action['allocation_strategy']

        # Base allocation
        computing_request = task_info.get('computing_requirement', 0.0)
        storage_request = task_info.get('storage_requirement', 0.0)

        # Adjust based on strategy
        # Aggressive strategy allocates more to finish faster
        computing_allocation = computing_request * (1.0 + strategy * 0.5)
        storage_allocation = storage_request * (1.0 + strategy * 0.2)

        return {
            'computing': float(computing_allocation),
            'storage': float(storage_allocation),
        }

    def compute_price(self, task_info: Dict[str, Any],
                     action: Dict[str, float]) -> float:
        """
        Compute price for processing a task.

        Args:
            task_info: Information about the task
            action: Current action from the policy

        Returns:
            Price for the task
        """
        # Base price calculation
        base_price = (task_info.get('computing_requirement', 0.0) * 0.1 +
                     task_info.get('storage_requirement', 0.0) * 0.05)

        # Apply pricing factor from policy
        price = base_price * action['pricing_factor']

        # Adjust based on current load
        current_load = task_info.get('current_load', 0.5)
        if current_load > 0.8:
            price *= 1.5  # Premium pricing when busy
        elif current_load < 0.3:
            price *= 0.8  # Discount pricing to attract tasks

        return float(price)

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
