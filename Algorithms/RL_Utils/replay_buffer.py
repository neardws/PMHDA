"""
Experience Replay Buffer for Deep Reinforcement Learning
"""

import numpy as np
import random
from typing import Tuple, List, Dict, Any
from collections import deque, namedtuple
import torch


Transition = namedtuple('Transition',
                       ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Standard experience replay buffer for off-policy RL algorithms.
    """

    def __init__(self, capacity: int, seed: int = 42):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    def push(self, state: np.ndarray, action: np.ndarray,
             reward: float, next_state: np.ndarray, done: bool) -> None:
        """
        Add a transition to the buffer.
        """
        transition = Transition(state, action, reward, next_state, done)
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))

        states = np.array(batch.state)
        actions = np.array(batch.action)
        rewards = np.array(batch.reward).reshape(-1, 1)
        next_states = np.array(batch.next_state)
        dones = np.array(batch.done).reshape(-1, 1)

        return states, actions, rewards, next_states, dones

    def sample_torch(self, batch_size: int, device: str = 'cpu') -> Tuple[torch.Tensor, ...]:
        """
        Sample a batch and convert to PyTorch tensors.
        """
        states, actions, rewards, next_states, dones = self.sample(batch_size)

        return (
            torch.FloatTensor(states).to(device),
            torch.FloatTensor(actions).to(device),
            torch.FloatTensor(rewards).to(device),
            torch.FloatTensor(next_states).to(device),
            torch.FloatTensor(dones).to(device)
        )

    def __len__(self) -> int:
        return len(self.buffer)

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay buffer.
    Implements proportional prioritization from:
    "Prioritized Experience Replay" (Schaul et al., 2016)
    """

    def __init__(self, capacity: int, alpha: float = 0.6,
                 beta: float = 0.4, beta_increment: float = 0.001,
                 seed: int = 42):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent
            beta_increment: Increment for beta annealing
            seed: Random seed
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.seed = seed

        random.seed(seed)
        np.random.seed(seed)

        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.position = 0

    def push(self, state: np.ndarray, action: np.ndarray,
             reward: float, next_state: np.ndarray, done: bool) -> None:
        """Add a transition with maximum priority."""
        max_priority = self.priorities.max() if self.buffer else 1.0

        transition = Transition(state, action, reward, next_state, done)

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition

        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch using prioritized sampling.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.position]

        # Calculate sampling probabilities
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()

        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size,
                                  p=probabilities, replace=False)

        # Calculate importance sampling weights
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()

        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        # Extract transitions
        transitions = [self.buffer[idx] for idx in indices]
        batch = Transition(*zip(*transitions))

        states = np.array(batch.state)
        actions = np.array(batch.action)
        rewards = np.array(batch.reward).reshape(-1, 1)
        next_states = np.array(batch.next_state)
        dones = np.array(batch.done).reshape(-1, 1)

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions
            priorities: New priority values (typically TD errors)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6  # Add small constant to avoid zero priority

    def __len__(self) -> int:
        return len(self.buffer)


class MultiAgentReplayBuffer:
    """
    Replay buffer for multi-agent environments.
    Stores experiences for multiple agents with shared observations.
    """

    def __init__(self, capacity: int, num_agents: int, seed: int = 42):
        """
        Initialize multi-agent replay buffer.

        Args:
            capacity: Maximum number of transitions
            num_agents: Number of agents
            seed: Random seed
        """
        self.capacity = capacity
        self.num_agents = num_agents
        self.seed = seed

        random.seed(seed)
        np.random.seed(seed)

        self.buffer = deque(maxlen=capacity)

    def push(self, states: List[np.ndarray], actions: List[np.ndarray],
             rewards: List[float], next_states: List[np.ndarray],
             dones: List[bool]) -> None:
        """
        Add a multi-agent transition.

        Args:
            states: List of states for each agent
            actions: List of actions for each agent
            rewards: List of rewards for each agent
            next_states: List of next states for each agent
            dones: List of done flags for each agent
        """
        transition = {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'next_states': next_states,
            'dones': dones
        }
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Dict[str, List[np.ndarray]]:
        """
        Sample a batch of multi-agent transitions.

        Returns:
            Dictionary with keys: states, actions, rewards, next_states, dones
            Each value is a list of arrays (one per agent)
        """
        transitions = random.sample(self.buffer, batch_size)

        batch = {
            'states': [[] for _ in range(self.num_agents)],
            'actions': [[] for _ in range(self.num_agents)],
            'rewards': [[] for _ in range(self.num_agents)],
            'next_states': [[] for _ in range(self.num_agents)],
            'dones': [[] for _ in range(self.num_agents)]
        }

        for transition in transitions:
            for i in range(self.num_agents):
                batch['states'][i].append(transition['states'][i])
                batch['actions'][i].append(transition['actions'][i])
                batch['rewards'][i].append(transition['rewards'][i])
                batch['next_states'][i].append(transition['next_states'][i])
                batch['dones'][i].append(transition['dones'][i])

        # Convert to numpy arrays
        for key in batch:
            batch[key] = [np.array(agent_data) for agent_data in batch[key]]

        return batch

    def __len__(self) -> int:
        return len(self.buffer)
