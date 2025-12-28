"""
Multi-Agent Deep Deterministic Policy Gradient (MADDPG)
Implements Centralized Training with Decentralized Execution (CTDE)
"""

import sys
sys.path.append(r"/Users/neardws/Documents/GitHub/Pre-Matching-based-Hierarchical-Auction/")

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict

from Algorithms.Multi_Agent_DDPG.vehicle_agent import VehicleAgent
from Algorithms.Multi_Agent_DDPG.edge_agent import EdgeAgent
from Algorithms.Multi_Agent_DDPG.networks import CentralizedCriticNetwork
from Algorithms.RL_Utils.replay_buffer import MultiAgentReplayBuffer


class MADDPGAgent:
    """
    Multi-Agent DDPG coordinator.
    Manages vehicle and edge agents with centralized training.
    """

    def __init__(self,
                 vehicle_state_dim: int,
                 vehicle_action_dim: int,
                 edge_state_dim: int,
                 edge_action_dim: int,
                 num_edge_agents: int,
                 max_vehicle_agents: int,
                 ddpg_config: Dict[str, Any],
                 use_centralized_critic: bool = True,
                 use_attention: bool = True,
                 share_replay_buffer: bool = True,
                 device: str = 'cpu'):
        """
        Initialize MADDPG coordinator.

        Args:
            vehicle_state_dim: Vehicle agent state dimension
            vehicle_action_dim: Vehicle agent action dimension
            edge_state_dim: Edge agent state dimension
            edge_action_dim: Edge agent action dimension
            num_edge_agents: Number of edge agents (fixed)
            max_vehicle_agents: Maximum number of vehicle agents
            ddpg_config: DDPG configuration dictionary
            use_centralized_critic: Use centralized critic for CTDE
            use_attention: Use attention in centralized critic
            share_replay_buffer: Share replay buffer across agents
            device: Device to run on
        """
        self.vehicle_state_dim = vehicle_state_dim
        self.vehicle_action_dim = vehicle_action_dim
        self.edge_state_dim = edge_state_dim
        self.edge_action_dim = edge_action_dim
        self.num_edge_agents = num_edge_agents
        self.max_vehicle_agents = max_vehicle_agents
        self.use_centralized_critic = use_centralized_critic
        self.use_attention = use_attention
        self.share_replay_buffer = share_replay_buffer
        self.device = device

        # Flatten nested DDPG config for agent initialization
        self.ddpg_flat_config = self._flatten_ddpg_config(ddpg_config)

        # Vehicle agents (dynamic)
        self.vehicle_agents: Dict[int, VehicleAgent] = {}

        # Edge agents (fixed)
        self.edge_agents: List[EdgeAgent] = []
        for i in range(num_edge_agents):
            edge_agent = EdgeAgent(
                agent_id=i,
                state_dim=edge_state_dim,
                action_dim=edge_action_dim,
                **self.ddpg_flat_config,
                device=device
            )
            self.edge_agents.append(edge_agent)

        # Shared replay buffer
        if share_replay_buffer:
            total_agents = max_vehicle_agents + num_edge_agents
            self.shared_buffer = MultiAgentReplayBuffer(
                capacity=ddpg_config.get('training', {}).get('buffer_size', 1000000),
                num_agents=total_agents
            )
        else:
            self.shared_buffer = None

        # Centralized critics (one per agent for CTDE)
        if use_centralized_critic:
            self._init_centralized_critics(ddpg_config)

        # Training statistics
        self.update_counter = 0
        self.episode_counter = 0

    def _flatten_ddpg_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Flatten nested DDPG configuration to flat dictionary for agent initialization.

        Args:
            config: Nested DDPG configuration

        Returns:
            Flattened configuration dictionary
        """
        flat_config = {}

        # Extract from 'network' section
        if 'network' in config:
            flat_config['actor_hidden_dims'] = config['network'].get('actor_hidden_dims', [256, 256])
            flat_config['critic_hidden_dims'] = config['network'].get('critic_hidden_dims', [256, 256])

        # Extract from 'training' section
        if 'training' in config:
            flat_config['actor_lr'] = config['training'].get('actor_lr', 0.0001)
            flat_config['critic_lr'] = config['training'].get('critic_lr', 0.001)
            flat_config['gamma'] = config['training'].get('gamma', 0.99)
            flat_config['tau'] = config['training'].get('tau', 0.005)
            flat_config['buffer_size'] = config['training'].get('buffer_size', 1000000)
            flat_config['batch_size'] = config['training'].get('batch_size', 1024)

        # Extract from 'exploration' section
        if 'exploration' in config:
            flat_config['noise_stddev'] = config['exploration'].get('noise_stddev', 0.1)
            flat_config['noise_decay'] = config['exploration'].get('noise_decay', 0.995)
            flat_config['min_noise'] = config['exploration'].get('min_noise', 0.01)

        return flat_config

    def _init_centralized_critics(self, config: Dict[str, Any]):
        """Initialize centralized critic networks."""
        # Global state dimension (all agents' states)
        global_state_dim = (self.max_vehicle_agents * self.vehicle_state_dim +
                           self.num_edge_agents * self.edge_state_dim)

        # Total action dimension (all agents' actions)
        total_action_dim = (self.max_vehicle_agents * self.vehicle_action_dim +
                           self.num_edge_agents * self.edge_action_dim)

        # Create centralized critics for each edge agent
        self.edge_centralized_critics = []
        self.edge_target_centralized_critics = []
        self.edge_critic_optimizers = []

        for i in range(self.num_edge_agents):
            critic = CentralizedCriticNetwork(
                global_state_dim=global_state_dim,
                total_action_dim=total_action_dim,
                hidden_dims=config.get('critic_hidden_dims', [256, 256]),
                use_attention=self.use_attention,
                num_agents=self.max_vehicle_agents + self.num_edge_agents
            ).to(self.device)

            target_critic = CentralizedCriticNetwork(
                global_state_dim=global_state_dim,
                total_action_dim=total_action_dim,
                hidden_dims=config.get('critic_hidden_dims', [256, 256]),
                use_attention=self.use_attention,
                num_agents=self.max_vehicle_agents + self.num_edge_agents
            ).to(self.device)

            target_critic.load_state_dict(critic.state_dict())

            optimizer = optim.Adam(
                critic.parameters(),
                lr=config.get('critic_lr', 0.001)
            )

            self.edge_centralized_critics.append(critic)
            self.edge_target_centralized_critics.append(target_critic)
            self.edge_critic_optimizers.append(optimizer)

        # Create centralized critics for vehicle agents (shared architecture)
        self.vehicle_centralized_critic = CentralizedCriticNetwork(
            global_state_dim=global_state_dim,
            total_action_dim=total_action_dim,
            hidden_dims=config.get('critic_hidden_dims', [256, 256]),
            use_attention=self.use_attention,
            num_agents=self.max_vehicle_agents + self.num_edge_agents
        ).to(self.device)

        self.vehicle_target_centralized_critic = CentralizedCriticNetwork(
            global_state_dim=global_state_dim,
            total_action_dim=total_action_dim,
            hidden_dims=config.get('critic_hidden_dims', [256, 256]),
            use_attention=self.use_attention,
            num_agents=self.max_vehicle_agents + self.num_edge_agents
        ).to(self.device)

        self.vehicle_target_centralized_critic.load_state_dict(
            self.vehicle_centralized_critic.state_dict()
        )

        self.vehicle_critic_optimizer = optim.Adam(
            self.vehicle_centralized_critic.parameters(),
            lr=config.get('critic_lr', 0.001)
        )

    def add_vehicle_agent(self, agent_id: int, config: Dict[str, Any]) -> VehicleAgent:
        """
        Add a new vehicle agent.

        Args:
            agent_id: Unique ID for the vehicle
            config: DDPG configuration

        Returns:
            Created vehicle agent
        """
        vehicle_agent = VehicleAgent(
            agent_id=agent_id,
            state_dim=self.vehicle_state_dim,
            action_dim=self.vehicle_action_dim,
            **config,
            device=self.device
        )
        self.vehicle_agents[agent_id] = vehicle_agent
        return vehicle_agent

    def remove_vehicle_agent(self, agent_id: int):
        """Remove a vehicle agent."""
        if agent_id in self.vehicle_agents:
            del self.vehicle_agents[agent_id]

    def select_actions(self, observations: Dict[int, np.ndarray],
                      agent_type: str = 'all',
                      add_noise: bool = True) -> Dict[int, np.ndarray]:
        """
        Select actions for all agents (decentralized execution).

        Args:
            observations: Dictionary mapping agent_id to observation
            agent_type: 'all', 'vehicle', or 'edge'
            add_noise: Whether to add exploration noise

        Returns:
            Dictionary mapping agent_id to action
        """
        actions = {}

        # Vehicle agents
        if agent_type in ['all', 'vehicle']:
            for agent_id, obs in observations.items():
                if agent_id in self.vehicle_agents:
                    action = self.vehicle_agents[agent_id].select_action(
                        obs, add_noise=add_noise
                    )
                    actions[agent_id] = action

        # Edge agents
        if agent_type in ['all', 'edge']:
            for i, edge_agent in enumerate(self.edge_agents):
                edge_id = f'edge_{i}'
                if edge_id in observations:
                    action = edge_agent.select_action(
                        observations[edge_id], add_noise=add_noise
                    )
                    actions[edge_id] = action

        return actions

    def store_transition(self, states: List[np.ndarray],
                        actions: List[np.ndarray],
                        rewards: List[float],
                        next_states: List[np.ndarray],
                        dones: List[bool]):
        """
        Store multi-agent transition.

        Args:
            states: List of states for all agents
            actions: List of actions for all agents
            rewards: List of rewards for all agents
            next_states: List of next states for all agents
            dones: List of done flags for all agents
        """
        if self.share_replay_buffer and self.shared_buffer is not None:
            self.shared_buffer.push(states, actions, rewards, next_states, dones)
        else:
            # Store in individual agent buffers
            for i, vehicle_agent in enumerate(self.vehicle_agents.values()):
                if i < len(states):
                    vehicle_agent.store_transition(
                        states[i], actions[i], rewards[i],
                        next_states[i], dones[i]
                    )

            # Use max_vehicle_agents because states list is structured as
            # [vehicle_0..max_vehicle_agents-1, edge_0..num_edge_agents-1]
            for i, edge_agent in enumerate(self.edge_agents):
                idx = self.max_vehicle_agents + i
                if idx < len(states):
                    edge_agent.store_transition(
                        states[idx], actions[idx], rewards[idx],
                        next_states[idx], dones[idx]
                    )

    def update(self, batch_size: int = 1024) -> Dict[str, float]:
        """
        Update all agents (centralized training).

        Args:
            batch_size: Batch size for training

        Returns:
            Dictionary of training metrics
        """
        if self.share_replay_buffer:
            if len(self.shared_buffer) < batch_size:
                return {}

        metrics = defaultdict(list)

        # Update vehicle agents with centralized critic
        if self.use_centralized_critic:
            vehicle_metrics = self._update_with_centralized_critic(
                batch_size, agent_type='vehicle'
            )
            for key, value in vehicle_metrics.items():
                metrics[f'vehicle/{key}'].append(value)

        # Update edge agents with centralized critic
        if self.use_centralized_critic:
            edge_metrics = self._update_with_centralized_critic(
                batch_size, agent_type='edge'
            )
            for key, value in edge_metrics.items():
                metrics[f'edge/{key}'].append(value)

        # Aggregate metrics
        avg_metrics = {}
        for key, values in metrics.items():
            avg_metrics[key] = np.mean(values) if values else 0.0

        self.update_counter += 1
        return avg_metrics

    def _update_with_centralized_critic(self, batch_size: int,
                                       agent_type: str) -> Dict[str, float]:
        """
        Update agents using centralized critic.

        Args:
            batch_size: Training batch size
            agent_type: 'vehicle' or 'edge'

        Returns:
            Training metrics
        """
        # Sample batch from shared buffer
        if not self.shared_buffer or len(self.shared_buffer) < batch_size:
            return {}

        batch = self.shared_buffer.sample(batch_size)

        # Convert to tensors
        states_list = [torch.FloatTensor(s).to(self.device) for s in batch['states']]
        actions_list = [torch.FloatTensor(a).to(self.device) for a in batch['actions']]
        rewards_list = [torch.FloatTensor(r).to(self.device) for r in batch['rewards']]
        next_states_list = [torch.FloatTensor(ns).to(self.device) for ns in batch['next_states']]
        dones_list = [torch.FloatTensor(d).to(self.device) for d in batch['dones']]

        # Concatenate for global state and actions
        global_states = torch.cat(states_list, dim=-1)
        global_actions = torch.cat(actions_list, dim=-1)
        global_next_states = torch.cat(next_states_list, dim=-1)

        metrics = {}

        if agent_type == 'vehicle':
            # Update vehicle agents
            for i, vehicle_agent in enumerate(self.vehicle_agents.values()):
                # Update actor using centralized critic
                actor_loss = self._update_actor_with_centralized_critic(
                    vehicle_agent, i, states_list, global_states,
                    self.vehicle_centralized_critic
                )

                # Update centralized critic
                critic_loss, q_value = self._update_centralized_critic(
                    i, global_states, global_actions, rewards_list[i],
                    global_next_states, dones_list[i],
                    self.vehicle_centralized_critic,
                    self.vehicle_target_centralized_critic,
                    self.vehicle_critic_optimizer,
                    next_states_list, actions_list
                )

                metrics[f'actor_loss_{i}'] = actor_loss
                metrics[f'critic_loss_{i}'] = critic_loss
                metrics[f'q_value_{i}'] = q_value

        elif agent_type == 'edge':
            # Update edge agents
            for i, edge_agent in enumerate(self.edge_agents):
                # Use max_vehicle_agents (not len(vehicle_agents)) because states_list
                # is structured with max_vehicle_agents slots for vehicles
                agent_idx = self.max_vehicle_agents + i

                # Update actor
                actor_loss = self._update_actor_with_centralized_critic(
                    edge_agent, agent_idx, states_list, global_states,
                    self.edge_centralized_critics[i]
                )

                # Update centralized critic
                critic_loss, q_value = self._update_centralized_critic(
                    agent_idx, global_states, global_actions,
                    rewards_list[agent_idx], global_next_states,
                    dones_list[agent_idx],
                    self.edge_centralized_critics[i],
                    self.edge_target_centralized_critics[i],
                    self.edge_critic_optimizers[i],
                    next_states_list, actions_list
                )

                metrics[f'actor_loss_{i}'] = actor_loss
                metrics[f'critic_loss_{i}'] = critic_loss
                metrics[f'q_value_{i}'] = q_value

        return metrics

    def _update_actor_with_centralized_critic(self, agent, agent_idx: int,
                                             states_list: List[torch.Tensor],
                                             global_states: torch.Tensor,
                                             centralized_critic) -> float:
        """Update actor using centralized critic."""
        # Get action from agent's actor
        agent_state = states_list[agent_idx]
        agent_action = agent.actor(agent_state)

        # Construct global action with agent's new action
        # This is for computing gradient through actor
        # Other agents' actions are detached
        global_action_for_gradient = []
        for i in range(len(states_list)):
            if i == agent_idx:
                global_action_for_gradient.append(agent_action)
            else:
                # Use current actions (detached)
                with torch.no_grad():
                    if i < self.max_vehicle_agents:
                        # Vehicle agent slot
                        vehicle_agents_list = list(self.vehicle_agents.values())
                        if i < len(vehicle_agents_list):
                            other_agent = vehicle_agents_list[i]
                            other_action = other_agent.actor(states_list[i])
                        else:
                            # Empty vehicle slot - use zero action
                            batch_size = states_list[i].shape[0]
                            other_action = torch.zeros(batch_size, self.vehicle_action_dim, device=self.device)
                    else:
                        # Edge agent
                        edge_idx = i - self.max_vehicle_agents
                        other_agent = self.edge_agents[edge_idx]
                        other_action = other_agent.actor(states_list[i])
                global_action_for_gradient.append(other_action.detach())

        global_action_tensor = torch.cat(global_action_for_gradient, dim=-1)

        # Compute actor loss
        actor_loss = -centralized_critic(global_states, global_action_tensor).mean()

        # Update actor
        agent.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), max_norm=1.0)
        agent.actor_optimizer.step()

        return actor_loss.item()

    def _update_centralized_critic(self, agent_idx: int,
                                   global_states: torch.Tensor,
                                   global_actions: torch.Tensor,
                                   rewards: torch.Tensor,
                                   global_next_states: torch.Tensor,
                                   dones: torch.Tensor,
                                   critic, target_critic, optimizer,
                                   next_states_list: List[torch.Tensor],
                                   actions_list: List[torch.Tensor]) -> Tuple[float, float]:
        """Update centralized critic."""
        # Compute target Q-value
        with torch.no_grad():
            # Get next actions from all target actors
            next_actions = []
            for i in range(len(next_states_list)):
                if i < self.max_vehicle_agents:
                    # Vehicle agent slot
                    vehicle_agents_list = list(self.vehicle_agents.values())
                    if i < len(vehicle_agents_list):
                        agent = vehicle_agents_list[i]
                        next_action = agent.target_actor(next_states_list[i])
                    else:
                        # Empty vehicle slot - use zero action
                        batch_size = next_states_list[i].shape[0]
                        next_action = torch.zeros(batch_size, self.vehicle_action_dim, device=self.device)
                else:
                    # Edge agent
                    edge_idx = i - self.max_vehicle_agents
                    agent = self.edge_agents[edge_idx]
                    next_action = agent.target_actor(next_states_list[i])
                next_actions.append(next_action)

            global_next_actions = torch.cat(next_actions, dim=-1)

            target_q = target_critic(global_next_states, global_next_actions)
            target_value = rewards.unsqueeze(-1) + (1 - dones.unsqueeze(-1)) * 0.99 * target_q

        # Compute current Q-value
        current_q = critic(global_states, global_actions)

        # Critic loss
        critic_loss = nn.MSELoss()(current_q, target_value)

        # Update critic
        optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
        optimizer.step()

        return critic_loss.item(), current_q.mean().item()

    def save(self, path_prefix: str):
        """Save all agents."""
        # Save vehicle agents
        for agent_id, agent in self.vehicle_agents.items():
            agent.save(f"{path_prefix}_vehicle_{agent_id}.pt")

        # Save edge agents
        for i, agent in enumerate(self.edge_agents):
            agent.save(f"{path_prefix}_edge_{i}.pt")

        # Save centralized critics
        if self.use_centralized_critic:
            torch.save({
                'vehicle_critic': self.vehicle_centralized_critic.state_dict(),
                'vehicle_target_critic': self.vehicle_target_centralized_critic.state_dict(),
                'edge_critics': [c.state_dict() for c in self.edge_centralized_critics],
                'edge_target_critics': [c.state_dict() for c in self.edge_target_centralized_critics],
            }, f"{path_prefix}_centralized_critics.pt")

    def load(self, path_prefix: str, checkpoint_prefix: str = None):
        """
        Load all agents.

        Args:
            path_prefix: Directory path or file prefix for checkpoints
            checkpoint_prefix: Optional checkpoint file prefix (e.g., 'checkpoint_episode_500')
                             If provided, will load files like 'checkpoint_episode_500_vehicle_0.pt'
                             from the path_prefix directory.
        """
        import os

        if checkpoint_prefix:
            # Load from directory with specific checkpoint prefix
            base_dir = path_prefix
            file_prefix = os.path.join(base_dir, checkpoint_prefix)
        else:
            # Load from path_prefix directly (backward compatible)
            file_prefix = path_prefix

        # Load vehicle agents
        for agent_id, agent in self.vehicle_agents.items():
            agent.load(f"{file_prefix}_vehicle_{agent_id}.pt")

        # Load edge agents
        for i, agent in enumerate(self.edge_agents):
            agent.load(f"{file_prefix}_edge_{i}.pt")

        # Load centralized critics
        if self.use_centralized_critic:
            checkpoint = torch.load(
                f"{file_prefix}_centralized_critics.pt",
                map_location=self.device
            )
            self.vehicle_centralized_critic.load_state_dict(checkpoint['vehicle_critic'])
            self.vehicle_target_centralized_critic.load_state_dict(checkpoint['vehicle_target_critic'])

            for i, state_dict in enumerate(checkpoint['edge_critics']):
                self.edge_centralized_critics[i].load_state_dict(state_dict)

            for i, state_dict in enumerate(checkpoint['edge_target_critics']):
                self.edge_target_centralized_critics[i].load_state_dict(state_dict)

    def reset_noise(self):
        """Reset exploration noise for all agents."""
        for agent in self.vehicle_agents.values():
            agent.reset_noise()
        for agent in self.edge_agents:
            agent.reset_noise()
