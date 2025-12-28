"""
Base DDPG Agent
Implements core DDPG algorithm for a single agent
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, Any, Optional
import copy

from Algorithms.Multi_Agent_DDPG.networks import ActorNetwork, CriticNetwork
from Algorithms.RL_Utils.replay_buffer import ReplayBuffer


class OUNoise:
    """Ornstein-Uhlenbeck noise for exploration."""

    def __init__(self, action_dim: int, mu: float = 0.0, theta: float = 0.15,
                 sigma: float = 0.2):
        """
        Initialize OU noise.

        Args:
            action_dim: Dimension of action space
            mu: Mean of noise
            theta: Speed of mean reversion
            sigma: Volatility
        """
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(action_dim) * mu
        self.reset()

    def reset(self):
        """Reset noise state."""
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self) -> np.ndarray:
        """Sample noise."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
        self.state = self.state + dx
        return self.state


class DDPGAgent:
    """
    Deep Deterministic Policy Gradient agent.
    Base class for vehicle and edge agents.
    """

    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 actor_hidden_dims: list = [256, 256],
                 critic_hidden_dims: list = [256, 256],
                 actor_lr: float = 0.0001,
                 critic_lr: float = 0.001,
                 gamma: float = 0.99,
                 tau: float = 0.01,
                 buffer_size: int = 1000000,
                 batch_size: int = 256,
                 noise_stddev: float = 0.2,
                 noise_decay: float = 0.9999,
                 min_noise: float = 0.01,
                 device: str = 'cpu'):
        """
        Initialize DDPG agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            actor_hidden_dims: Actor network hidden dimensions
            critic_hidden_dims: Critic network hidden dimensions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            buffer_size: Replay buffer size
            batch_size: Training batch size
            noise_stddev: Standard deviation of exploration noise
            noise_decay: Noise decay factor
            min_noise: Minimum noise level
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device

        # Actor networks
        self.actor = ActorNetwork(
            state_dim, action_dim, actor_hidden_dims
        ).to(device)

        self.target_actor = ActorNetwork(
            state_dim, action_dim, actor_hidden_dims
        ).to(device)

        self.target_actor.load_state_dict(self.actor.state_dict())

        # Critic networks
        self.critic = CriticNetwork(
            state_dim, action_dim, critic_hidden_dims
        ).to(device)

        self.target_critic = CriticNetwork(
            state_dim, action_dim, critic_hidden_dims
        ).to(device)

        self.target_critic.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)

        # Exploration noise
        self.noise = OUNoise(action_dim, sigma=noise_stddev)
        self.noise_stddev = noise_stddev
        self.noise_decay = noise_decay
        self.min_noise = min_noise
        self.current_noise_stddev = noise_stddev

        # Training counter
        self.update_counter = 0

    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select action using current policy.

        Args:
            state: Current state
            add_noise: Whether to add exploration noise

        Returns:
            Action array
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy()[0]

        if add_noise:
            noise = self.noise.sample() * self.current_noise_stddev
            action = action + noise
            action = np.clip(action, -1, 1)

            # Decay noise
            self.current_noise_stddev = max(
                self.min_noise,
                self.current_noise_stddev * self.noise_decay
            )

        return action

    def update(self, use_target_critic: bool = True) -> Dict[str, float]:
        """
        Update actor and critic networks.

        Args:
            use_target_critic: Whether to use target critic for computing targets

        Returns:
            Dictionary of training metrics
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample_torch(
            self.batch_size, self.device
        )

        # Update critic
        with torch.no_grad():
            next_actions = self.target_actor(next_states)
            if use_target_critic:
                target_q = self.target_critic(next_states, next_actions)
            else:
                target_q = self.critic(next_states, next_actions)

            target_value = rewards + (1 - dones) * self.gamma * target_q

        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # Update actor
        actor_actions = self.actor(states)
        actor_loss = -self.critic(states, actor_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # Soft update target networks
        self._soft_update()

        self.update_counter += 1

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'q_value': current_q.mean().item(),
            'noise_stddev': self.current_noise_stddev,
        }

    def _soft_update(self):
        """Soft update target networks."""
        for param, target_param in zip(self.actor.parameters(),
                                       self.target_actor.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        for param, target_param in zip(self.critic.parameters(),
                                       self.target_critic.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

    def store_transition(self, state: np.ndarray, action: np.ndarray,
                        reward: float, next_state: np.ndarray, done: bool):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def reset_noise(self):
        """Reset exploration noise."""
        self.noise.reset()

    def save(self, path: str):
        """Save agent."""
        torch.save({
            'actor': self.actor.state_dict(),
            'target_actor': self.target_actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'noise_stddev': self.current_noise_stddev,
            'update_counter': self.update_counter,
        }, path)

    def load(self, path: str):
        """Load agent."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.target_actor.load_state_dict(checkpoint['target_actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.current_noise_stddev = checkpoint['noise_stddev']
        self.update_counter = checkpoint['update_counter']

    def set_train_mode(self, mode: bool = True):
        """Set training mode."""
        if mode:
            self.actor.train()
            self.critic.train()
        else:
            self.actor.eval()
            self.critic.eval()
