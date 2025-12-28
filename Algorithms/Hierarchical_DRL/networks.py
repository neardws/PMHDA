"""
Neural Network Architectures for Hierarchical DRL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple


class DQNNetwork(nn.Module):
    """
    Deep Q-Network with optional Dueling architecture.
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256, 128],
                 activation: str = 'relu',
                 use_dueling: bool = True):
        """
        Initialize DQN network.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions
            activation: Activation function name
            use_dueling: Whether to use dueling architecture
        """
        super(DQNNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_dueling = use_dueling

        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'elu':
            self.activation = F.elu
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Feature extractor
        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim
        self.feature_layers = nn.ModuleList(layers)

        if use_dueling:
            # Dueling DQN: separate value and advantage streams
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_dims[-1], 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )

            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_dims[-1], 128),
                nn.ReLU(),
                nn.Linear(128, action_dim)
            )
        else:
            # Standard DQN
            self.q_head = nn.Linear(hidden_dims[-1], action_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            Q-values [batch_size, action_dim]
        """
        # Feature extraction
        x = state
        for layer in self.feature_layers:
            x = self.activation(layer(x))

        if self.use_dueling:
            # Dueling architecture
            value = self.value_stream(x)
            advantage = self.advantage_stream(x)

            # Combine value and advantage
            # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
            q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        else:
            # Standard Q-network
            q_values = self.q_head(x)

        return q_values


class SACActorNetwork(nn.Module):
    """
    SAC Actor Network (Gaussian policy).
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 activation: str = 'relu',
                 log_std_min: float = -20.0,
                 log_std_max: float = 2.0):
        """
        Initialize SAC actor network.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions
            activation: Activation function name
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
        """
        super(SACActorNetwork, self).__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Shared layers
        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim
        self.shared_layers = nn.ModuleList(layers)

        # Mean and log_std heads
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            Tuple of (mean, log_std)
        """
        x = state
        for layer in self.shared_layers:
            x = self.activation(layer(x))

        mean = self.mean_head(x)
        log_std = self.log_std_head(x)

        # Clamp log_std to prevent numerical instability
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)

        return mean, log_std

    def sample(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            state: State tensor
            deterministic: If True, return mean action

        Returns:
            Tuple of (action, log_prob)
        """
        mean, log_std = self.forward(state)

        if deterministic:
            # Return mean action
            action = torch.tanh(mean)
            return action, None

        # Sample from Gaussian distribution
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Reparameterization trick

        # Apply tanh squashing
        action = torch.tanh(x_t)

        # Calculate log probability
        log_prob = normal.log_prob(x_t)
        # Enforcing action bounds (tanh)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob


class SACCriticNetwork(nn.Module):
    """
    SAC Critic Network (Q-function).
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 activation: str = 'relu'):
        """
        Initialize SAC critic network.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions
            activation: Activation function name
        """
        super(SACCriticNetwork, self).__init__()

        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Q-network layers
        layers = []
        input_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim
        self.layers = nn.ModuleList(layers)

        # Output layer
        self.q_head = nn.Linear(hidden_dims[-1], 1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]
            action: Action tensor [batch_size, action_dim]

        Returns:
            Q-value [batch_size, 1]
        """
        x = torch.cat([state, action], dim=-1)

        for layer in self.layers:
            x = self.activation(layer(x))

        q_value = self.q_head(x)
        return q_value


class TwinCriticNetwork(nn.Module):
    """
    Twin Critic Networks for SAC (reduces overestimation).
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 activation: str = 'relu'):
        """Initialize twin critic networks."""
        super(TwinCriticNetwork, self).__init__()

        self.q1 = SACCriticNetwork(state_dim, action_dim, hidden_dims, activation)
        self.q2 = SACCriticNetwork(state_dim, action_dim, hidden_dims, activation)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both critics.

        Returns:
            Tuple of (q1_value, q2_value)
        """
        q1 = self.q1(state, action)
        q2 = self.q2(state, action)
        return q1, q2

    def q1_forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass through first critic only."""
        return self.q1(state, action)
