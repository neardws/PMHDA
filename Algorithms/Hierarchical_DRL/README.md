# Hierarchical Deep Reinforcement Learning Implementation

This document summarizes the implementation of the Hierarchical DRL (DQN+SAC) algorithm for vehicular edge computing task offloading.

## Implementation Status

### ✅ Completed Components

#### 1. RL Infrastructure (`Algorithms/RL_Utils/`)
- **replay_buffer.py**: Standard, prioritized, and multi-agent replay buffers
- **normalization.py**: State and reward normalization utilities
- **logging_utils.py**: TensorBoard integration and metrics tracking
- **checkpoint.py**: Model saving and loading

#### 2. Environment Base (`Environment/rl_env_base.py`)
- Gym-like interface wrapping the existing VEC environment
- State feature extraction from vehicles, edges, and tasks
- Reward function based on task success rate, latency, and resource utilization
- Observation and reward normalization

#### 3. Hierarchical DRL Components (`Algorithms/Hierarchical_DRL/`)

**Network Architectures (`networks.py`)**:
- `DQNNetwork`: Deep Q-Network with optional Dueling architecture
- `SACActorNetwork`: Gaussian policy network for SAC
- `SACCriticNetwork`: Q-function network for SAC
- `TwinCriticNetwork`: Twin critics to reduce overestimation

**High-Level DQN (`high_level_dqn.py`)**:
- Discrete action selection for offloading targets
- Double DQN with Dueling architecture
- Epsilon-greedy exploration
- Target network with periodic updates

**Low-Level SAC (`low_level_sac.py`)**:
- Continuous resource allocation
- Maximum entropy RL with automatic temperature tuning
- Twin critic networks
- Soft target updates

**Hierarchical Coordinator (`hierarchical_agent.py`)**:
- Manages interaction between DQN and SAC
- Intrinsic reward computation for low-level
- Coordinated training with configurable update frequencies
- Unified model saving/loading

#### 4. Configuration (`Configs/hdrl_config.yaml`)
- Hyperparameters for both high-level and low-level agents
- Training configuration
- Logging and evaluation settings

## Architecture Overview

```
┌─────────────────────────────────────────────────┐
│           Hierarchical DRL Agent                │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌─────────────────┐   ┌────────────────────┐  │
│  │  High-Level DQN │   │  Low-Level SAC     │  │
│  │                 │   │                    │  │
│  │  • Selects      │   │  • Determines      │  │
│  │    offloading   │──>│    resource        │  │
│  │    target       │   │    allocation      │  │
│  │  • Discrete     │   │  • Continuous      │  │
│  │    action       │   │    action          │  │
│  └─────────────────┘   └────────────────────┘  │
│          │                     │                │
│          └─────────┬───────────┘                │
│                    │                            │
└────────────────────┼────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │  VEC RL Environment    │
        │                        │
        │  • State extraction    │
        │  • Reward calculation  │
        │  • Action execution    │
        └────────────────────────┘
```

## Usage

### Next Steps for Complete Implementation

The following components still need to be implemented:

1. **Hierarchical DRL Environment** (`Environment/hdrl_env.py`):
   ```python
   class HDRLEnv(VECRLEnvBase):
       - Implement _create_observation_space()
       - Implement _create_action_space()
       - Implement _get_observation() for both levels
       - Implement _action_to_env_action()
       - Split states for high-level and low-level
   ```

2. **Experiment Script** (`Experiment/experiment_hdrl.py`):
   ```python
   - Load configuration from YAML
   - Initialize environment and hierarchical agent
   - Training loop with episode management
   - Evaluation every N episodes
   - Checkpoint saving
   - TensorBoard logging
   ```

3. **README** (`Algorithms/Hierarchical_DRL/README.md`):
   - Algorithm description
   - Usage instructions
   - Hyperparameter tuning guide

## State Space Design

### High-Level State (for DQN)
- **Global features**: Number of vehicles/edges, time progress, cloud resources
- **Aggregated vehicle features**: Average position, speed, available resources
- **Aggregated edge features**: Average load, available resources
- **Task features**: Current task queue length, average deadline

### Low-Level State (for SAC)
- **High-level decision**: One-hot encoding of selected offloading target
- **Detailed resource state**: Specific node's available computing/storage
- **Task requirements**: Data size, computing cycles, deadline
- **Channel quality**: SINR, distance to target

## Action Space Design

### High-Level Action (DQN)
Discrete: `action_dim = 1 + num_server_vehicles + num_edges + 1`
- 0: Local processing
- 1 to N: Server vehicles
- N+1 to N+M: Edge nodes
- N+M+1: Cloud

### Low-Level Action (SAC)
Continuous: `action_dim = 1` (resource allocation ratio ∈ [0, 1])
- Maps to computing resource percentage allocated to the task

## Training Workflow

1. **Initialization**:
   - Create environment with profile
   - Initialize hierarchical agent
   - Load configuration

2. **Episode Loop**:
   - Reset environment
   - For each time step:
     - Get high-level and low-level states
     - Select hierarchical action
     - Execute in environment
     - Store transitions
     - Update both agents

3. **Evaluation**:
   - Run deterministic episodes
   - Compare with PMHA, VEC, ECC baselines
   - Log metrics to TensorBoard

4. **Checkpointing**:
   - Save best model based on success rate
   - Save periodic checkpoints

## Key Implementation Details

- **Reward Shaping**: Combined reward = 2.0 * success_rate + 0.5 * latency_penalty + 0.3 * resource_efficiency
- **Intrinsic Rewards**: Low-level receives intrinsic rewards for efficient resource allocation
- **Update Frequency**: High-level updates less frequently than low-level
- **Exploration**: Epsilon decay for DQN, entropy regularization for SAC
- **Normalization**: Running mean/std for both observations and rewards

## Dependencies

Install required packages:
```bash
pip install -r requirements_rl.txt
```

Main dependencies:
- PyTorch >= 2.0.0
- Gymnasium >= 0.29.0
- TensorBoard
- NumPy, YAML

## File Structure

```
Algorithms/
├── RL_Utils/
│   ├── __init__.py
│   ├── replay_buffer.py
│   ├── normalization.py
│   ├── logging_utils.py
│   └── checkpoint.py
├── Hierarchical_DRL/
│   ├── __init__.py
│   ├── networks.py
│   ├── high_level_dqn.py
│   ├── low_level_sac.py
│   ├── hierarchical_agent.py
│   └── [TODO] README.md
Environment/
├── rl_env_base.py
└── [TODO] hdrl_env.py
Configs/
└── hdrl_config.yaml
Experiment/
└── [TODO] experiment_hdrl.py
```

## Performance Expectations

Based on the hierarchical architecture:
- **Convergence**: Expected within 5000-10000 episodes
- **Success Rate**: Target > 85% (compared to PMHA)
- **Latency**: Should be competitive with auction-based methods
- **Training Time**: ~8-12 hours on GPU for full training

## Next Algorithm: Multi-Agent DDPG

After completing Hierarchical DRL, we will implement Multi-Agent DDPG with:
- Vehicle agents and edge agents
- CTDE (Centralized Training, Decentralized Execution)
- Communication and coordination mechanisms
