"""
Observation Normalizer for RL Algorithms
观察归一化器

This normalizer transforms raw environment features to normalized observations
for RL algorithms. It does NOT affect environment dynamics - only the representation
that RL agents see.

Key Features:
- Uses actual profile values (not hardcoded constants)
- Clips to [-clip_range, +clip_range] to match training
- Can save/load normalization statistics from training
- Optional online estimation if training stats unavailable
"""

import numpy as np
from typing import Dict, Any, Optional, List
import os


class ObservationNormalizer:
    """
    观察归一化器
    
    注意：这只是表示层转换，不影响环境动力学
    """
    
    def __init__(
        self,
        max_computing: float,
        max_storage: float,
        max_data_size: float,
        max_deadline: float,
        max_distance: float = 1000.0,
        max_speed: float = 30.0,
        clip_range: float = 10.0,
    ):
        """
        初始化归一化器
        
        Args:
            max_computing: 最大计算能力（GHz，从profile获取）
            max_storage: 最大存储（MB，从profile获取）
            max_data_size: 最大数据大小（MB，从profile获取）
            max_deadline: 最大截止时间（秒，从profile获取）
            max_distance: 最大距离（米，合理估计）
            max_speed: 最大速度（m/s，合理估计）
            clip_range: 裁剪范围（训练时为10.0）
        """
        # 归一化常数（使用实际profile值）
        self.max_computing = max_computing
        self.max_storage = max_storage
        self.max_data_size = max_data_size
        self.max_deadline = max_deadline
        self.max_distance = max_distance
        self.max_speed = max_speed
        self.clip_range = clip_range
        
        # 运行时统计（可选，用于在线估计）
        self.online_mean = None
        self.online_std = None
        self.online_count = 0
        
        # 训练统计（从文件加载）
        self.training_mean = None
        self.training_std = None
        self.use_training_stats = False
    
    def normalize(self, raw_features: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        归一化原始特征
        
        Args:
            raw_features: 原始特征字典（来自UnifiedVECEnvironment）
        
        Returns:
            归一化后的特征字典
        """
        # 提取和归一化各类特征
        normalized = {}
        
        # 车辆特征
        client_vehicles = raw_features['client_vehicles']
        server_vehicles = raw_features['server_vehicles']
        
        if len(client_vehicles) > 0:
            normalized['client_vehicle_features'] = self._normalize_vehicle_features(
                client_vehicles, raw_features['now']
            )
        else:
            normalized['client_vehicle_features'] = np.zeros((0, 8), dtype=np.float32)
        
        if len(server_vehicles) > 0:
            normalized['server_vehicle_features'] = self._normalize_vehicle_features(
                server_vehicles, raw_features['now']
            )
        else:
            normalized['server_vehicle_features'] = np.zeros((0, 8), dtype=np.float32)
        
        # 边缘节点特征
        edge_nodes = raw_features['edge_nodes']
        if len(edge_nodes) > 0:
            normalized['edge_features'] = self._normalize_edge_features(
                edge_nodes, raw_features['now']
            )
        else:
            normalized['edge_features'] = np.zeros((0, 4), dtype=np.float32)
        
        # 云特征
        cloud = raw_features['cloud']
        normalized['cloud_features'] = self._normalize_cloud_features(
            cloud, raw_features['now']
        )
        
        # 全局特征
        normalized['global_features'] = self._normalize_global_features(
            raw_features
        )
        
        # 应用裁剪
        normalized = self._clip_features(normalized)
        
        return normalized
    
    def _normalize_vehicle_features(
        self, 
        vehicles: List, 
        now: int
    ) -> np.ndarray:
        """归一化车辆特征"""
        features = []
        
        for v in vehicles:
            try:
                mobility = v.get_mobility(now)
            except (IndexError, ValueError):
                # 如果now超出范围，使用最后一个
                mobility = v.get_mobilities()[-1]
            
            # 安全地获取可用资源（避免越界）
            try:
                available_computing = v.get_available_computing_capability(now)
                available_storage = v.get_available_storage_capability(now)
            except (IndexError, ValueError):
                # 使用初始值
                available_computing = v.get_computing_capability()
                available_storage = v.get_storage_capability()
            
            feature = [
                mobility.get_x() / self.max_distance,
                mobility.get_y() / self.max_distance,
                mobility.get_speed() / self.max_speed,
                mobility.get_direction() / 360.0,
                available_computing / v.get_computing_capability(),
                available_storage / v.get_storage_capability(),
                v.get_transmission_power() / 100.0,
                len(v.get_tasks_by_time(now)) / 10.0,
            ]
            features.append(feature)
        
        return np.array(features, dtype=np.float32)
    
    def _normalize_edge_features(
        self,
        edge_nodes: List,
        now: int
    ) -> np.ndarray:
        """归一化边缘节点特征"""
        features = []
        
        for e in edge_nodes:
            # 安全地获取可用资源
            try:
                available_computing = e.get_available_computing_capability(now)
                available_storage = e.get_available_storage_capability(now)
            except (IndexError, ValueError):
                available_computing = e.get_computing_capability()
                available_storage = e.get_storage_capability()
            
            feature = [
                e.get_mobility().get_x() / self.max_distance,
                e.get_mobility().get_y() / self.max_distance,
                available_computing / e.get_computing_capability(),
                available_storage / e.get_storage_capability(),
            ]
            features.append(feature)
        
        return np.array(features, dtype=np.float32)
    
    def _normalize_cloud_features(self, cloud, now: int) -> np.ndarray:
        """归一化云特征"""
        # 安全地获取可用资源
        try:
            available_computing = cloud.get_available_computing_capability(now)
            available_storage = cloud.get_available_storage_capability(now)
        except (IndexError, ValueError):
            available_computing = cloud.get_computing_capability()
            available_storage = cloud.get_storage_capability()
        
        feature = np.array([
            available_computing / cloud.get_computing_capability(),
            available_storage / cloud.get_storage_capability(),
        ], dtype=np.float32)
        
        return feature
    
    def _normalize_global_features(self, raw_features: Dict) -> np.ndarray:
        """归一化全局特征"""
        client_count = len(raw_features['client_vehicles'])
        server_count = len(raw_features['server_vehicles'])
        edge_count = len(raw_features['edge_nodes'])
        
        # 时间进度（假设最大1500步）
        time_progress = raw_features['now'] / 1500.0
        
        feature = np.array([
            client_count / 100.0,
            server_count / 100.0,
            edge_count / 10.0,
            time_progress,
        ], dtype=np.float32)
        
        return feature
    
    def _clip_features(self, features: Dict) -> Dict:
        """裁剪特征到指定范围"""
        clipped = {}
        for key, value in features.items():
            if isinstance(value, np.ndarray):
                clipped[key] = np.clip(value, -self.clip_range, self.clip_range)
            else:
                clipped[key] = value
        return clipped
    
    # ========== 统计估计和保存/加载 ==========
    
    def update_online_statistics(self, features: Dict):
        """
        更新在线统计（增量式）
        
        Args:
            features: 归一化后的特征
        """
        # 将所有特征展平为一维
        flat_features = self._flatten_features(features)
        
        if self.online_mean is None:
            self.online_mean = flat_features
            self.online_std = np.ones_like(flat_features)
        else:
            # 增量更新
            self.online_count += 1
            alpha = 1.0 / min(self.online_count, 1000)  # 衰减系数
            
            self.online_mean = (1 - alpha) * self.online_mean + alpha * flat_features
            self.online_std = (1 - alpha) * self.online_std + alpha * np.abs(flat_features - self.online_mean)
    
    def _flatten_features(self, features: Dict) -> np.ndarray:
        """将特征字典展平为一维数组"""
        flat = []
        for key in sorted(features.keys()):
            value = features[key]
            if isinstance(value, np.ndarray):
                flat.append(value.flatten())
        
        if flat:
            return np.concatenate(flat)
        else:
            return np.array([])
    
    def estimate_from_samples(self, samples: List[Dict]):
        """
        从样本估计统计信息
        
        Args:
            samples: 观察样本列表
        """
        if not samples:
            return
        
        # 收集所有样本
        all_features = [self._flatten_features(s) for s in samples]
        
        # 确保所有样本维度相同
        max_len = max(len(f) for f in all_features)
        padded = []
        for f in all_features:
            if len(f) < max_len:
                padded_f = np.zeros(max_len)
                padded_f[:len(f)] = f
                padded.append(padded_f)
            else:
                padded.append(f)
        
        # 计算统计
        all_features_array = np.array(padded)
        self.online_mean = np.mean(all_features_array, axis=0)
        self.online_std = np.std(all_features_array, axis=0) + 1e-8
        
        print(f"✓ Estimated normalization from {len(samples)} samples")
    
    def save_statistics(self, path: str):
        """
        保存归一化统计
        
        Args:
            path: 保存路径（.npz文件）
        """
        stats = {
            'max_computing': self.max_computing,
            'max_storage': self.max_storage,
            'max_data_size': self.max_data_size,
            'max_deadline': self.max_deadline,
            'max_distance': self.max_distance,
            'max_speed': self.max_speed,
            'clip_range': self.clip_range,
        }
        
        if self.online_mean is not None:
            stats['online_mean'] = self.online_mean
            stats['online_std'] = self.online_std
        
        if self.training_mean is not None:
            stats['training_mean'] = self.training_mean
            stats['training_std'] = self.training_std
        
        np.savez(path, **stats)
        print(f"✓ Saved normalization statistics to {path}")
    
    def load_statistics(self, path: str):
        """
        加载归一化统计
        
        Args:
            path: 统计文件路径
        """
        if not os.path.exists(path):
            print(f"⚠ Warning: Statistics file not found: {path}")
            return False
        
        data = np.load(path, allow_pickle=True)
        
        # 加载常数
        self.max_computing = float(data['max_computing'])
        self.max_storage = float(data['max_storage'])
        self.max_data_size = float(data['max_data_size'])
        self.max_deadline = float(data['max_deadline'])
        
        if 'max_distance' in data:
            self.max_distance = float(data['max_distance'])
        if 'max_speed' in data:
            self.max_speed = float(data['max_speed'])
        if 'clip_range' in data:
            self.clip_range = float(data['clip_range'])
        
        # 加载训练统计
        if 'training_mean' in data:
            self.training_mean = data['training_mean']
            self.training_std = data['training_std']
            self.use_training_stats = True
            print(f"✓ Loaded training normalization statistics from {path}")
        elif 'online_mean' in data:
            self.online_mean = data['online_mean']
            self.online_std = data['online_std']
            print(f"✓ Loaded online normalization statistics from {path}")
        
        return True
    
    def __repr__(self) -> str:
        return (f"ObservationNormalizer(max_computing={self.max_computing}, "
                f"max_storage={self.max_storage}, clip_range={self.clip_range}, "
                f"use_training_stats={self.use_training_stats})")
