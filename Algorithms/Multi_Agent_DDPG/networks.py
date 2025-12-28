"""
Neural Network Architectures for Multi-Agent DDPG
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


class ActorNetwork(nn.Module):
    """
    Actor network for DDPG.
    Maps state to continuous action.
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 activation: str = 'relu'):
        """
        Initialize actor network.

        Args:
            state_dim: Dimension of state
            action_dim: Dimension of action
            hidden_dims: Hidden layer dimensions
            activation: Activation function
        """
        super(ActorNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Activation
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network layers
        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim

        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(hidden_dims[-1], action_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

        # Initialize output layer with small weights
        nn.init.uniform_(self.output_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.output_layer.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            Action tensor [batch_size, action_dim] in [-1, 1]
        """
        x = state
        for layer in self.layers:
            x = self.activation(layer(x))

        action = torch.tanh(self.output_layer(x))
        return action


class CriticNetwork(nn.Module):
    """
    Critic network for DDPG.
    Maps (state, action) to Q-value.
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 activation: str = 'relu'):
        """
        Initialize critic network.

        Args:
            state_dim: Dimension of state
            action_dim: Dimension of action
            hidden_dims: Hidden layer dimensions
            activation: Activation function
        """
        super(CriticNetwork, self).__init__()

        # Activation
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # State processing layers
        self.state_layer = nn.Linear(state_dim, hidden_dims[0])

        # Action processing layer
        self.action_layer = nn.Linear(action_dim, hidden_dims[0])

        # Combined layers
        layers = []
        input_dim = hidden_dims[0]
        for hidden_dim in hidden_dims[1:]:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim

        self.layers = nn.ModuleList(layers)
        self.q_layer = nn.Linear(hidden_dims[-1], 1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

        # Initialize output layer with small weights
        nn.init.uniform_(self.q_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.q_layer.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]
            action: Action tensor [batch_size, action_dim]

        Returns:
            Q-value [batch_size, 1]
        """
        # Process state and action separately then combine
        state_features = self.activation(self.state_layer(state))
        action_features = self.activation(self.action_layer(action))

        x = state_features + action_features

        for layer in self.layers:
            x = self.activation(layer(x))

        q_value = self.q_layer(x)
        return q_value


class CentralizedCriticNetwork(nn.Module):
    """
    Centralized critic for MADDPG.
    Takes global state and all agents' actions as input.
    """

    def __init__(self, global_state_dim: int, total_action_dim: int,
                 hidden_dims: List[int] = [256, 256],
                 use_attention: bool = False,
                 num_agents: Optional[int] = None):
        """
        Initialize centralized critic.

        Args:
            global_state_dim: Dimension of global state
            total_action_dim: Sum of all agents' action dimensions
            hidden_dims: Hidden layer dimensions
            use_attention: Whether to use attention mechanism
            num_agents: Number of agents (required if use_attention=True)
        """
        super(CentralizedCriticNetwork, self).__init__()

        self.use_attention = use_attention

        if use_attention and num_agents is None:
            raise ValueError("num_agents must be specified when use_attention=True")

        # Input processing
        input_dim = global_state_dim + total_action_dim

        if use_attention:
            # Attention mechanism for handling variable number of agents
            self.attention = AttentionModule(total_action_dim, num_agents)
            input_dim = global_state_dim + total_action_dim  # After attention

        # Build network
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim

        self.layers = nn.ModuleList(layers)
        self.q_layer = nn.Linear(hidden_dims[-1], 1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)

        nn.init.uniform_(self.q_layer.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.q_layer.bias, -3e-3, 3e-3)

    def forward(self, global_state: torch.Tensor,
                all_actions: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            global_state: Global state [batch_size, global_state_dim]
            all_actions: All agents' actions [batch_size, total_action_dim]

        Returns:
            Q-value [batch_size, 1]
        """
        if self.use_attention:
            # Apply attention to actions
            all_actions = self.attention(all_actions)

        x = torch.cat([global_state, all_actions], dim=-1)

        for layer in self.layers:
            x = F.relu(layer(x))

        q_value = self.q_layer(x)
        return q_value


class AttentionModule(nn.Module):
    """
    Attention mechanism for aggregating agent information.
    """

    def __init__(self, input_dim: int, num_agents: int):
        """
        Initialize attention module.

        Args:
            input_dim: Dimension of input features
            num_agents: Number of agents
        """
        super(AttentionModule, self).__init__()

        self.num_agents = num_agents
        self.input_dim = input_dim

        # Attention layers
        self.query = nn.Linear(input_dim, 64)
        self.key = nn.Linear(input_dim, 64)
        self.value = nn.Linear(input_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention.

        Args:
            x: Input tensor [batch_size, total_dim]

        Returns:
            Attended features [batch_size, total_dim]
        """
        batch_size = x.size(0)

        # Reshape to separate agents
        # Assume x is concatenated actions from all agents
        # x: [batch_size, num_agents * action_dim]
        action_dim = self.input_dim // self.num_agents
        x_reshaped = x.view(batch_size, self.num_agents, action_dim)

        # Compute attention scores
        Q = self.query(x_reshaped)  # [batch, num_agents, 64]
        K = self.key(x_reshaped)    # [batch, num_agents, 64]
        V = self.value(x_reshaped)  # [batch, num_agents, action_dim]

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(64)
        attention_weights = F.softmax(scores, dim=-1)

        # Apply attention
        attended = torch.matmul(attention_weights, V)  # [batch, num_agents, action_dim]

        # Reshape back
        output = attended.view(batch_size, -1)
        return output
