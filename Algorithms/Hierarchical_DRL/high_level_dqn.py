"""
High-Level DQN Agent for Offloading Target Selection
Selects where to offload tasks: local, vehicles, edge nodes, or cloud
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional, Dict, Any
import copy

from Algorithms.Hierarchical_DRL.networks import DQNNetwork
from Algorithms.RL_Utils.replay_buffer import ReplayBuffer


class HighLevelDQN:
    """
    High-level DQN agent for discrete offloading target selection.
    Uses Double DQN and Dueling DQN for improved performance.
    """

    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dims: list = [256, 256, 128],
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 target_update_freq: int = 100,
                 buffer_size: int = 100000,
                 batch_size: int = 64,
                 use_dueling: bool = True,
                 use_double: bool = True,
                 device: str = 'cpu'):
        """
        Initialize high-level DQN agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Number of discrete actions (offloading targets)
            hidden_dims: Hidden layer dimensions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay rate
            target_update_freq: Frequency to update target network
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            use_dueling: Use dueling DQN architecture
            use_double: Use double DQN for target calculation
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.use_double = use_double
        self.device = device

        # Q-networks
        self.q_network = DQNNetwork(
            state_dim, action_dim, hidden_dims,
            activation='relu', use_dueling=use_dueling
        ).to(device)

        self.target_network = DQNNetwork(
            state_dim, action_dim, hidden_dims,
            activation='relu', use_dueling=use_dueling
        ).to(device)

        # Initialize target network with same weights
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)

        # Exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Training counters
        self.update_counter = 0
        self.episode_counter = 0

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            deterministic: If True, select greedy action

        Returns:
            Selected action (index)
        """
        # Epsilon-greedy exploration
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)

        # Greedy action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def update(self) -> Dict[str, float]:
        """
        Update Q-network using a batch from replay buffer.

        Returns:
            Dictionary of training metrics
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample_torch(
            self.batch_size, self.device
        )

        # Convert actions to long tensor and reshape
        actions = actions.long().view(-1, 1)

        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions)

        # Target Q-values
        with torch.no_grad():
            if self.use_double:
                # Double DQN: select action with online network, evaluate with target network
                next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN
                next_q_values = self.target_network(next_states).max(dim=1, keepdim=True)[0]

            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Update target network
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return {
            'high_level/loss': loss.item(),
            'high_level/q_value': current_q_values.mean().item(),
            'high_level/epsilon': self.epsilon,
        }

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, np.array([action]), reward, next_state, done)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for all actions in a given state.

        Args:
            state: State array

        Returns:
            Q-values array
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy()[0]

    def save(self, path: str) -> None:
        """Save model."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'update_counter': self.update_counter,
        }, path)

    def load(self, path: str) -> None:
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.update_counter = checkpoint['update_counter']

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """
        Get action probabilities using epsilon-greedy policy.

        Args:
            state: State array

        Returns:
            Action probabilities
        """
        q_values = self.get_q_values(state)
        probs = np.ones(self.action_dim) * self.epsilon / self.action_dim

        best_action = np.argmax(q_values)
        probs[best_action] += 1.0 - self.epsilon

        return probs

    def set_epsilon(self, epsilon: float) -> None:
        """Set epsilon for exploration."""
        self.epsilon = epsilon

    def reset_episode(self) -> None:
        """Reset episode counter."""
        self.episode_counter += 1
