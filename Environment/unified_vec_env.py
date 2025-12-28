"""
Unified Vehicular Edge Computing Environment
统一的车辆边缘计算环境

This module provides a unified environment interface that ensures all algorithms
(traditional: PMHA, VEC, ECC, RA, LVP; RL: HDRL, MADDPG) run on exactly the same
underlying environment dynamics.

Key Features:
- Shared core environment (env.py) for all algorithms
- Fixed 111-dim action space with runtime masking (Solution 1)
- Optional observation normalization (RL only, doesn't affect consistency)
- Composite reward function (2.0*success + 0.5*latency + 0.3*efficiency)
- Deterministic initialization with fixed seeds
"""

import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")

import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass

from Environment.env import env
from Environment.env_profile import env_profile
from Strategy.strategy import action
from Objects.vehicle_object import vehicle
from Objects.edge_node_object import edge_node
from Objects.cloud_server_object import cloud_server
from Objects.task_object import task


@dataclass
class ActionSpaceInfo:
    """动作空间信息"""
    mode: str                    # 'fixed' or 'dynamic'
    max_dim: int                 # 最大维度（111）
    current_dim: int             # 当前实际维度
    server_vehicle_count: int    # 当前服务器车辆数
    edge_node_count: int         # 边缘节点数
    local_idx: int               # local索引（0）
    server_range: Tuple[int, int]  # 服务器车辆范围
    edge_range: Tuple[int, int]    # 边缘节点范围
    cloud_idx: int               # 云索引
    action_mask: np.ndarray      # 有效动作掩码


class UnifiedVECEnvironment:
    """
    统一的车辆边缘计算环境
    
    确保所有算法在完全相同的环境动力学上运行：
    - 相同的状态转移逻辑
    - 相同的奖励计算
    - 相同的任务判定
    - 相同的随机种子
    
    不同之处仅在表示层：
    - 传统算法：直接访问core_env，不使用观察
    - RL算法：使用归一化后的观察
    """
    
    def __init__(
        self,
        profile: env_profile,
        mode: str = 'evaluation',
        seed: Optional[int] = None,
        normalize_obs: bool = False,
        action_space_mode: str = 'fixed',
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        """
        初始化统一环境
        
        Args:
            profile: 环境配置对象
            mode: 'training' 或 'evaluation'
            seed: 固定随机种子（None则使用profile中的种子）
            normalize_obs: 是否归一化观察（传统算法=False, RL算法=True）
            action_space_mode: 动作空间模式（'fixed'使用填充+掩码）
            reward_weights: 奖励权重字典 {'success': 2.0, 'latency': 0.5, 'efficiency': 0.3}
        """
        self.profile = profile
        self.mode = mode
        self.normalize_obs = normalize_obs
        self.action_space_mode = action_space_mode
        
        # 奖励权重（复合奖励）
        if reward_weights is None:
            self.reward_weights = {
                'success': 2.0,
                'latency': 0.5,
                'efficiency': 0.3
            }
        else:
            self.reward_weights = reward_weights
        
        # === 核心环境（所有算法共享，保证一致性） ===
        self._initialize_core_env(seed)
        
        # === 动作空间配置 ===
        if action_space_mode == 'fixed':
            # 方案1：固定111维 (1 + 100车辆 + 9边缘 + 1云)
            self.max_action_dim = 1 + 100 + profile.get_edge_num() + 1
            self.vehicle_slots = 100
            self.edge_slots = profile.get_edge_num()
        else:
            raise ValueError(f"Unsupported action_space_mode: {action_space_mode}")
        
        # === 观察归一化器（仅RL算法使用） ===
        self.observation_normalizer = None
        if normalize_obs:
            from Algorithms.RL_Utils.observation_normalizer import ObservationNormalizer
            self.observation_normalizer = ObservationNormalizer(
                max_computing=profile.get_max_computing_capability_of_edges(),
                max_storage=profile.get_max_storage_capability_of_edges(),
                max_data_size=profile.get_max_input_data_size_of_tasks(),
                max_deadline=profile.get_max_deadline_of_tasks(),
                clip_range=10.0
            )
        
        # 统计信息
        self.current_step = 0
        self.max_steps = profile.get_slot_length()
        self.episode_reward = 0.0
        self.episode_metrics = {}
    
    def _initialize_core_env(self, seed: Optional[int]):
        """初始化核心环境"""
        # 确定使用的种子
        if seed is not None:
            # 使用单个种子生成足够的种子
            task_seeds = [seed + i for i in range(max(1000, self.profile.get_task_num()))]
            vehicle_seeds = [seed + 10000 + i for i in range(self.profile.get_vehicle_num())]
            edge_seeds = [seed + 20000 + i for i in range(self.profile.get_edge_num())]
            cloud_seed = seed + 30000
        else:
            # 从配置获取种子，如果数量不足则自动生成
            task_seeds = self.profile.get_task_seeds()
            if len(task_seeds) < self.profile.get_task_num():
                base_seed = task_seeds[0] if task_seeds else 42
                task_seeds = [base_seed + i for i in range(self.profile.get_task_num())]
            
            vehicle_seeds = self.profile.get_vehicle_seeds()
            if len(vehicle_seeds) < self.profile.get_vehicle_num():
                base_seed = vehicle_seeds[0] if vehicle_seeds else 100
                vehicle_seeds = [base_seed + i for i in range(self.profile.get_vehicle_num())]
            
            edge_seeds = self.profile.get_edge_seeds()
            if len(edge_seeds) < self.profile.get_edge_num():
                base_seed = edge_seeds[0] if edge_seeds else 200
                edge_seeds = [base_seed + i for i in range(self.profile.get_edge_num())]
            
            cloud_seed = self.profile.get_cloud_seed()
        
        # 创建核心环境
        self.core_env = env(
            profile=self.profile,
            task_seeds=task_seeds,
            vehicle_seeds=vehicle_seeds,
            edge_seeds=edge_seeds,
            cloud_seed=cloud_seed,
        )
    
    # ========== 核心接口（所有算法使用） ==========
    
    def step(self, action_obj: action) -> Tuple[Any, float, bool, bool, Dict]:
        """
        执行一步环境交互
        
        Args:
            action_obj: 动作对象（来自Strategy.strategy）
        
        Returns:
            (observation, reward, done, truncated, info)
        """
        # 1. 执行动作（核心环境逻辑，所有算法相同）
        self.core_env.step(action_obj)
        self.current_step += 1
        
        # 2. 计算奖励（所有算法相同的复合奖励函数）
        reward = self._calculate_reward()
        self.episode_reward += reward
        
        # 3. 检查终止条件
        done = self._is_done()
        truncated = self.current_step >= self.max_steps
        
        # 4. 获取观察（这里才有归一化差异）
        observation = self._get_observation()
        
        # 5. 获取信息
        info = self._get_info()
        
        return observation, reward, done, truncated, info
    
    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict]:
        """
        重置环境
        
        Args:
            seed: 可选的随机种子（用于训练时增加多样性）
        
        Returns:
            (initial_observation, info)
        """
        # 重新创建核心环境
        self._initialize_core_env(seed)
        
        # 重置统计
        self.current_step = 0
        self.episode_reward = 0.0
        self.episode_metrics = {}
        
        # 获取初始观察
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    # ========== 奖励计算（所有算法相同） ==========
    
    def _calculate_reward(self) -> float:
        """
        计算奖励（复合奖励函数）
        
        所有算法使用相同的奖励计算逻辑：
        reward = w1 * success_rate + w2 * latency_penalty + w3 * resource_efficiency
        
        Returns:
            复合奖励值
        """
        now = self.core_env.get_now() - 1
        if now < 0 or now >= len(self.core_env._task_num_at_time):
            return 0.0
        
        # === 1. 任务成功率 (0 to 1) ===
        task_num = self.core_env._task_num_at_time[now]
        success_num = self.core_env._task_successfully_processed_num_at_time[now]
        success_rate = success_num / max(task_num, 1)
        
        # === 2. 平均延迟惩罚 (-1 to 0) ===
        avg_latency = self.core_env._average_processing_time_at_time[now]
        max_latency = self.profile.get_max_deadline_of_tasks()
        if max_latency > 0:
            latency_penalty = -min(avg_latency / max_latency, 1.0)
        else:
            latency_penalty = 0.0
        
        # === 3. 资源效率 (0 to 0.5) ===
        avg_computing = self.core_env._average_computing_capability_at_time[now]
        avg_storage = self.core_env._average_storage_capability_at_time[now]
        
        max_computing = self.profile.get_max_computing_capability_of_edges()
        max_storage = self.profile.get_max_storage_capability_of_edges()
        
        computing_util = avg_computing / max_computing if max_computing > 0 else 0
        storage_util = avg_storage / max_storage if max_storage > 0 else 0
        
        resource_efficiency = 0.5 * (computing_util + storage_util)
        
        # === 4. 复合奖励 ===
        reward = (
            self.reward_weights['success'] * success_rate +
            self.reward_weights['latency'] * latency_penalty +
            self.reward_weights['efficiency'] * resource_efficiency
        )
        
        return reward
    
    # ========== 观察获取（这里有归一化差异） ==========
    
    def _get_observation(self) -> Any:
        """
        获取观察
        
        - 传统算法：不使用观察，直接访问core_env
        - RL算法：使用归一化后的观察
        
        Returns:
            观察（如果启用归一化则为归一化后的，否则为原始特征）
        """
        # 提取原始状态特征
        raw_features = self._extract_raw_features()
        
        # 如果启用归一化（仅RL算法）
        if self.observation_normalizer is not None:
            return self.observation_normalizer.normalize(raw_features)
        else:
            return raw_features
    
    def _extract_raw_features(self) -> Dict[str, Any]:
        """
        提取原始状态特征（所有算法相同）
        
        Returns:
            原始特征字典
        """
        features = {
            'client_vehicles': self.core_env.get_client_vehicles(),
            'server_vehicles': self.core_env.get_server_vehicles(),
            'edge_nodes': self.core_env.get_edge_nodes(),
            'cloud': self.core_env.get_cloud(),
            'tasks': self.core_env.get_tasks(),
            'now': self.core_env.get_now(),
            'distance_matrix_cv_sv': self.core_env.get_distance_matrix_between_client_vehicles_and_server_vehicles(),
            'distance_matrix_cv_en': self.core_env.get_distance_matrix_between_client_vehicles_and_edge_nodes(),
            'v2v_range': self.core_env.get_vehicles_under_V2V_communication_range(),
            'v2i_range': self.core_env.get_vehicles_under_V2I_communication_range(),
        }
        
        return features
    
    # ========== 动作空间辅助（方案1专用） ==========
    
    def get_action_mask(self) -> np.ndarray:
        """
        获取当前有效动作掩码（方案1：填充+掩码）
        
        动作空间布局（固定111维）：
        - [0]: local
        - [1-100]: 服务器车辆（动态数量）
        - [101-109]: 边缘节点（固定9个）
        - [110]: 云
        
        Returns:
            [111] bool数组，True表示有效动作
        """
        if self.action_space_mode != 'fixed':
            return None
        
        mask = np.zeros(self.max_action_dim, dtype=bool)
        
        # 0: local（总是有效）
        mask[0] = True
        
        # 1~100: 服务器车辆（根据实际数量）
        server_count = len(self.core_env.get_server_vehicles())
        if server_count > 0:
            mask[1:1+server_count] = True
        
        # 101~109: 边缘节点（假设固定数量）
        edge_count = self.profile.get_edge_num()
        edge_start = 1 + self.vehicle_slots
        mask[edge_start:edge_start+edge_count] = True
        
        # 110: 云（总是有效）
        mask[self.max_action_dim - 1] = True
        
        return mask
    
    def get_action_space_info(self) -> ActionSpaceInfo:
        """
        获取动作空间详细信息（供算法使用）
        
        Returns:
            ActionSpaceInfo对象
        """
        server_count = len(self.core_env.get_server_vehicles())
        edge_count = self.profile.get_edge_num()
        
        edge_start = 1 + self.vehicle_slots
        
        info = ActionSpaceInfo(
            mode=self.action_space_mode,
            max_dim=self.max_action_dim,
            current_dim=1 + server_count + edge_count + 1,
            server_vehicle_count=server_count,
            edge_node_count=edge_count,
            local_idx=0,
            server_range=(1, 1 + server_count),
            edge_range=(edge_start, edge_start + edge_count),
            cloud_idx=self.max_action_dim - 1,
            action_mask=self.get_action_mask()
        )
        
        return info
    
    # ========== 信息获取 ==========
    
    def _get_info(self) -> Dict[str, Any]:
        """
        获取环境信息
        
        Returns:
            信息字典
        """
        now = self.core_env.get_now() - 1 if self.core_env.get_now() > 0 else 0
        safe_now = max(0, min(now, len(self.core_env._task_num_at_time) - 1))
        
        return {
            'step': self.current_step,
            'now': self.core_env.get_now(),
            'episode_reward': self.episode_reward,
            'client_vehicles': len(self.core_env.get_client_vehicles()),
            'server_vehicles': len(self.core_env.get_server_vehicles()),
            'task_num': self.core_env._task_num_at_time[safe_now],
            'success_num': self.core_env._task_successfully_processed_num_at_time[safe_now],
            'action_space_info': self.get_action_space_info(),
        }
    
    def _is_done(self) -> bool:
        """
        检查是否提前终止
        
        Returns:
            是否提前终止
        """
        # 默认不提前终止，只在达到max_steps时终止
        return False
    
    # ========== 直接访问接口（供传统算法使用） ==========
    
    def get_core_env(self) -> env:
        """
        获取核心环境对象
        
        传统算法可以直接访问底层环境，使用原有的接口
        
        Returns:
            核心env对象
        """
        return self.core_env
    
    def get_profile(self) -> env_profile:
        """获取环境配置"""
        return self.profile
    
    # ========== 评估指标 ==========
    
    def get_metrics(self, include_time_series: bool = False) -> Dict[str, Any]:
        """
        获取评估指标（所有算法相同）
        
        Args:
            include_time_series: 是否包含时间序列数据（默认False，只返回汇总值）
        
        Returns:
            指标字典
        """
        total_tasks = sum(self.core_env._task_num_at_time)
        total_success = sum(self.core_env._task_successfully_processed_num_at_time)
        
        # 避免除以零
        service_ratio = total_success / max(total_tasks, 1)
        
        # 计算平均延迟（只考虑非零值）
        non_zero_latencies = [t for t in self.core_env._average_processing_time_at_time if t > 0]
        avg_latency = np.mean(non_zero_latencies) if non_zero_latencies else 0.0
        
        # 计算平均传输时间
        non_zero_transmission = [t for t in self.core_env._average_transmission_time_at_time if t > 0]
        avg_transmission_time = np.mean(non_zero_transmission) if non_zero_transmission else 0.0
        
        # 计算平均计算时间
        non_zero_computing_time = [t for t in self.core_env._average_computing_time_at_time if t > 0]
        avg_computing_time = np.mean(non_zero_computing_time) if non_zero_computing_time else 0.0
        
        # 计算平均资源使用
        non_zero_computing = [c for c in self.core_env._average_computing_capability_at_time if c > 0]
        avg_computing = np.mean(non_zero_computing) if non_zero_computing else 0.0
        
        non_zero_storage = [s for s in self.core_env._average_storage_capability_at_time if s > 0]
        avg_storage = np.mean(non_zero_storage) if non_zero_storage else 0.0
        
        metrics = {
            # === 核心指标（汇总） ===
            'service_ratio': service_ratio,
            'total_tasks': total_tasks,
            'total_success': total_success,
            'total_failure': total_tasks - total_success,
            
            # === 任务成功分布（按位置） ===
            'local_success': sum(self.core_env._task_successfully_processed_num_at_local_at_time),
            'vehicle_success': sum(self.core_env._task_successfully_processed_num_at_vehicle_at_time),
            'edge_success': sum(self.core_env._task_successfully_processed_num_at_edge_at_time),
            'local_edge_success': sum(self.core_env._task_successfully_processed_num_at_local_edge_at_time),
            'other_edge_success': sum(self.core_env._task_successfully_processed_num_at_other_edge_at_time),
            'cloud_success': sum(self.core_env._task_successfully_processed_num_at_cloud_at_time),
            
            # === 任务处理分布（按位置，包含失败的） ===
            'local_processed': sum(self.core_env._task_processed_at_local_at_time),
            'vehicle_processed': sum(self.core_env._task_processed_at_vehicle_at_time),
            'edge_processed': sum(self.core_env._task_processed_at_edge_at_time),
            'local_edge_processed': sum(self.core_env._task_processed_at_local_edge_at_time),
            'other_edge_processed': sum(self.core_env._task_processed_at_other_edge_at_time),
            'cloud_processed': sum(self.core_env._task_processed_at_cloud_at_time),
            
            # === 性能指标（时间） ===
            'avg_latency': avg_latency,                    # 平均处理延迟（传输+计算）
            'avg_transmission_time': avg_transmission_time, # 平均传输时间
            'avg_computing_time': avg_computing_time,      # 平均计算时间
            
            # === 资源利用指标 ===
            'avg_computing_used': avg_computing,           # 平均计算资源使用
            'avg_storage_used': avg_storage,               # 平均存储资源使用
            
            # === Episode信息 ===
            'episode_reward': self.episode_reward,
            'episode_steps': self.current_step,
        }
        
        # === 可选：包含时间序列数据 ===
        if include_time_series:
            metrics['time_series'] = {
                # 任务数量时间序列
                'task_num_at_time': self.core_env._task_num_at_time,
                
                # 时间指标时间序列
                'avg_processing_time_at_time': self.core_env._average_processing_time_at_time,
                'avg_transmission_time_at_time': self.core_env._average_transmission_time_at_time,
                'avg_computing_time_at_time': self.core_env._average_computing_time_at_time,
                
                # 资源使用时间序列
                'avg_computing_capability_at_time': self.core_env._average_computing_capability_at_time,
                'avg_storage_capability_at_time': self.core_env._average_storage_capability_at_time,
                
                # 任务处理位置时间序列
                'task_processed_at_local_at_time': self.core_env._task_processed_at_local_at_time,
                'task_processed_at_vehicle_at_time': self.core_env._task_processed_at_vehicle_at_time,
                'task_processed_at_edge_at_time': self.core_env._task_processed_at_edge_at_time,
                'task_processed_at_local_edge_at_time': self.core_env._task_processed_at_local_edge_at_time,
                'task_processed_at_other_edge_at_time': self.core_env._task_processed_at_other_edge_at_time,
                'task_processed_at_cloud_at_time': self.core_env._task_processed_at_cloud_at_time,
                
                # 任务成功数量时间序列
                'task_successfully_processed_num_at_time': self.core_env._task_successfully_processed_num_at_time,
                'task_successfully_processed_num_at_local_at_time': self.core_env._task_successfully_processed_num_at_local_at_time,
                'task_successfully_processed_num_at_vehicle_at_time': self.core_env._task_successfully_processed_num_at_vehicle_at_time,
                'task_successfully_processed_num_at_edge_at_time': self.core_env._task_successfully_processed_num_at_edge_at_time,
                'task_successfully_processed_num_at_local_edge_at_time': self.core_env._task_successfully_processed_num_at_local_edge_at_time,
                'task_successfully_processed_num_at_other_edge_at_time': self.core_env._task_successfully_processed_num_at_other_edge_at_time,
                'task_successfully_processed_num_at_cloud_at_time': self.core_env._task_successfully_processed_num_at_cloud_at_time,
            }
        
        return metrics
    
    def save_results(self, alg_type: str, env_tag: str = ""):
        """
        保存结果到文件（兼容原有接口）
        
        Args:
            alg_type: 算法类型
            env_tag: 环境标签
        """
        self.core_env.save_results(alg_type=alg_type, env_tag=env_tag)
    
    # ========== 调试和可视化 ==========
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """
        渲染环境（可选）
        
        Args:
            mode: 渲染模式
        
        Returns:
            可选的渲染数组
        """
        if mode == 'human':
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Episode Reward: {self.episode_reward:.2f}")
            info = self._get_info()
            print(f"Client Vehicles: {info['client_vehicles']}")
            print(f"Server Vehicles: {info['server_vehicles']}")
            print(f"Tasks: {info['task_num']}, Success: {info['success_num']}")
            if info['task_num'] > 0:
                print(f"Success Rate: {info['success_num'] / info['task_num']:.2%}")
        
        return None
    
    def close(self):
        """关闭环境"""
        pass
    
    def __repr__(self) -> str:
        return (f"UnifiedVECEnvironment(mode={self.mode}, "
                f"normalize_obs={self.normalize_obs}, "
                f"action_space={self.action_space_mode}, "
                f"step={self.current_step}/{self.max_steps})")
