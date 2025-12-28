"""
Low-Level SAC Agent for Resource Allocation
Determines continuous resource allocation ratios given offloading target
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, Any, Optional

from Algorithms.Hierarchical_DRL.networks import SACActorNetwork, TwinCriticNetwork
from Algorithms.RL_Utils.replay_buffer import ReplayBuffer


class LowLevelSAC:
    """
    Low-level SAC agent for continuous resource allocation.
    Uses maximum entropy RL for robust exploration and learning.
    """

    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 actor_hidden_dims: list = [256, 256],
                 critic_hidden_dims: list = [256, 256],
                 actor_lr: float = 0.0003,
                 critic_lr: float = 0.0003,
                 alpha_lr: float = 0.0003,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 buffer_size: int = 1000000,
                 batch_size: int = 256,
                 target_entropy: Optional[float] = None,
                 device: str = 'cpu'):
        """
        Initialize low-level SAC agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of continuous action space
            actor_hidden_dims: Actor network hidden dimensions
            critic_hidden_dims: Critic network hidden dimensions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            alpha_lr: Temperature parameter learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            target_entropy: Target entropy (if None, set to -action_dim)
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device

        # Actor network
        self.actor = SACActorNetwork(
            state_dim, action_dim, actor_hidden_dims, activation='relu'
        ).to(device)

        # Twin critic networks
        self.critic = TwinCriticNetwork(
            state_dim, action_dim, critic_hidden_dims, activation='relu'
        ).to(device)

        # Target critic networks
        self.target_critic = TwinCriticNetwork(
            state_dim, action_dim, critic_hidden_dims, activation='relu'
        ).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.eval()

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        # Automatic entropy tuning
        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha = self.log_alpha.exp()
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)

        # Training counter
        self.update_counter = 0

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Select action from policy.

        Args:
            state: Current state
            deterministic: If True, return mean action

        Returns:
            Action array (continuous values in [-1, 1])
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, _ = self.actor.sample(state_tensor, deterministic=deterministic)
            action = action.cpu().numpy()[0]

        return action

    def update(self) -> Dict[str, float]:
        """
        Update actor and critic networks.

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
        critic_loss, q1_value, q2_value = self._update_critic(
            states, actions, rewards, next_states, dones
        )

        # Update actor
        actor_loss, entropy = self._update_actor(states)

        # Update alpha (temperature)
        alpha_loss = self._update_alpha(entropy)

        # Soft update target critic
        self._soft_update_target()

        self.update_counter += 1

        return {
            'low_level/critic_loss': critic_loss,
            'low_level/actor_loss': actor_loss,
            'low_level/alpha_loss': alpha_loss,
            'low_level/q1_value': q1_value,
            'low_level/q2_value': q2_value,
            'low_level/alpha': self.alpha.item(),
            'low_level/entropy': entropy,
        }

    def _update_critic(self, states: torch.Tensor, actions: torch.Tensor,
                      rewards: torch.Tensor, next_states: torch.Tensor,
                      dones: torch.Tensor) -> Tuple[float, float, float]:
        """Update critic networks."""
        with torch.no_grad():
            # Sample actions for next states
            next_actions, next_log_probs = self.actor.sample(next_states)

            # Target Q-values
            target_q1, target_q2 = self.target_critic(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_value = rewards + (1 - dones) * self.gamma * target_q

        # Current Q-values
        current_q1, current_q2 = self.critic(states, actions)

        # Critic loss
        critic_loss = nn.MSELoss()(current_q1, target_value) + \
                     nn.MSELoss()(current_q2, target_value)

        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        return critic_loss.item(), current_q1.mean().item(), current_q2.mean().item()

    def _update_actor(self, states: torch.Tensor) -> Tuple[float, float]:
        """Update actor network."""
        # Sample actions
        actions, log_probs = self.actor.sample(states)

        # Q-values for sampled actions
        q1, q2 = self.critic(states, actions)
        q = torch.min(q1, q2)

        # Actor loss (maximize Q - alpha * log_prob)
        actor_loss = (self.alpha * log_probs - q).mean()

        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        return actor_loss.item(), -log_probs.mean().item()

    def _update_alpha(self, entropy: float) -> float:
        """Update temperature parameter alpha."""
        # Alpha loss (entropy term)
        alpha_loss = -(self.log_alpha * (entropy + self.target_entropy)).mean()

        # Optimize alpha
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Update alpha value
        self.alpha = self.log_alpha.exp()

        return alpha_loss.item()

    def _soft_update_target(self) -> None:
        """Soft update target critic networks."""
        for param, target_param in zip(self.critic.parameters(),
                                       self.target_critic.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

    def store_transition(self, state: np.ndarray, action: np.ndarray, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def save(self, path: str) -> None:
        """Save model."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'log_alpha': self.log_alpha,
            'alpha_optimizer': self.alpha_optimizer.state_dict(),
            'update_counter': self.update_counter,
        }, path)

    def load(self, path: str) -> None:
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.log_alpha = checkpoint['log_alpha']
        self.alpha = self.log_alpha.exp()
        self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
        self.update_counter = checkpoint['update_counter']
