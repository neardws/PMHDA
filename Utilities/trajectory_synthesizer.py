"""
V2AIX轨迹合成器
将多个不同时间段的车辆轨迹合成到同一仿真时间窗口
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from Objects.mobility_object import mobility


class TrajectorySynthesizer:
    """轨迹合成器：从V2AIX数据中选择并合成多车轨迹"""
    
    # V2AIX RSU位置（Aachen城市）
    RSU_LOCATIONS = {
        'Heinrichsallee': (-2895, 6299),
        'Monheimsallee': (-2451, 6043),
        'Ponttor': (-3361, 6555),
        'Theaterstrasse': (-2691, 5854),
    }
    
    def __init__(
        self,
        trajectory_csv_path: str,
        target_duration: int = 100,
        min_trajectory_duration: float = 10.0,
        min_points_per_sec: float = 1.0,
        date_filter: str = None,
        max_rsu_distance: float = 5000.0,
    ):
        """
        初始化轨迹合成器
        
        Args:
            trajectory_csv_path: V2AIX轨迹CSV文件路径
            target_duration: 目标仿真时长（秒/时间步）
            min_trajectory_duration: 最小轨迹时长要求（秒）
            min_points_per_sec: 最小点密度要求（点/秒）
            date_filter: 日期过滤器，格式 "YYYY-MM-DD"，None表示不过滤
            max_rsu_distance: 最大RSU距离过滤（米），只保留距离RSU在此范围内的轨迹
        """
        self.trajectory_csv_path = trajectory_csv_path
        self.target_duration = target_duration
        self.min_trajectory_duration = min_trajectory_duration
        self.min_points_per_sec = min_points_per_sec
        self.date_filter = date_filter
        self.max_rsu_distance = max_rsu_distance
        
        self.df = None
        self.vehicle_stats = None
        self.good_vehicles = None
        
        self._load_and_analyze()
    
    def _min_rsu_distance(self, x: float, y: float) -> float:
        """计算点到最近RSU的距离"""
        return min(
            np.sqrt((x - rx)**2 + (y - ry)**2) 
            for rx, ry in self.RSU_LOCATIONS.values()
        )
    
    def _load_and_analyze(self):
        """加载数据并分析每辆车的轨迹质量"""
        print(f"[Synthesizer] Loading trajectories from {self.trajectory_csv_path}")
        self.df = pd.read_csv(self.trajectory_csv_path)
        
        # 过滤无效Vehicle_ID
        valid_mask = self.df['Vehicle_ID'].notna()
        self.df = self.df[valid_mask].copy()
        print(f"[Synthesizer] Valid trajectory points: {len(self.df)}")
        
        # 按日期过滤
        if self.date_filter:
            self.df['date'] = pd.to_datetime(self.df['Global_Time'], unit='ms').dt.strftime('%Y-%m-%d')
            before_filter = len(self.df)
            self.df = self.df[self.df['date'] == self.date_filter].copy()
            self.df = self.df.drop(columns=['date'])
            print(f"[Synthesizer] Date filter '{self.date_filter}': {before_filter} -> {len(self.df)} points")
        
        # 按RSU距离过滤
        if self.max_rsu_distance and self.max_rsu_distance > 0:
            before_filter = len(self.df)
            self.df['min_rsu_dist'] = self.df.apply(
                lambda r: self._min_rsu_distance(r['Local_X'], r['Local_Y']), axis=1
            )
            self.df = self.df[self.df['min_rsu_dist'] <= self.max_rsu_distance].copy()
            self.df = self.df.drop(columns=['min_rsu_dist'])
            print(f"[Synthesizer] RSU distance filter (<={self.max_rsu_distance}m): {before_filter} -> {len(self.df)} points")
            
            if len(self.df) == 0:
                print(f"[Synthesizer] WARNING: No trajectories within {self.max_rsu_distance}m of RSU!")
                print(f"[Synthesizer] RSU locations: {list(self.RSU_LOCATIONS.keys())}")
        
        # 计算每辆车的统计信息
        # 先计算每个点到RSU的距离
        self.df['point_rsu_dist'] = self.df.apply(
            lambda r: self._min_rsu_distance(r['Local_X'], r['Local_Y']), axis=1
        )
        
        self.vehicle_stats = self.df.groupby('Vehicle_ID').agg({
            'Global_Time': ['min', 'max', 'count'],
            'Local_X': ['first', 'last', 'mean'],
            'Local_Y': ['first', 'last', 'mean'],
            'v_Vel': ['mean'],
            'point_rsu_dist': ['min', 'mean', 'max'],
        })
        self.vehicle_stats.columns = [
            'start_time', 'end_time', 'points',
            'x_first', 'x_last', 'x_mean',
            'y_first', 'y_last', 'y_mean',
            'mean_vel',
            'min_rsu_dist', 'mean_rsu_dist', 'max_rsu_dist',
        ]
        self.vehicle_stats['duration_sec'] = (
            self.vehicle_stats['end_time'] - self.vehicle_stats['start_time']
        ) / 1000.0
        self.vehicle_stats['points_per_sec'] = (
            self.vehicle_stats['points'] / self.vehicle_stats['duration_sec'].clip(lower=0.1)
        )
        
        # 筛选高质量轨迹
        self.good_vehicles = self.vehicle_stats[
            (self.vehicle_stats['duration_sec'] >= self.min_trajectory_duration) &
            (self.vehicle_stats['points_per_sec'] >= self.min_points_per_sec)
        ].copy()
        
        # 按轨迹时长排序
        self.good_vehicles = self.good_vehicles.sort_values('duration_sec', ascending=False)
        
        print(f"[Synthesizer] High-quality trajectories: {len(self.good_vehicles)}")
        print(f"[Synthesizer]   >= {self.target_duration}s: {(self.good_vehicles['duration_sec'] >= self.target_duration).sum()}")
    
    def select_trajectories(self, num_vehicles: int, prefer_near_rsu: bool = True) -> List[int]:
        """
        选择轨迹
        
        Args:
            num_vehicles: 需要的车辆数量
            prefer_near_rsu: 是否优先选择RSU附近的轨迹
            
        Returns:
            选中的Vehicle_ID列表
        """
        available = len(self.good_vehicles)
        if num_vehicles > available:
            print(f"[Synthesizer] Warning: Requested {num_vehicles} vehicles, only {available} available")
            num_vehicles = available
        
        if prefer_near_rsu and 'mean_rsu_dist' in self.good_vehicles.columns:
            # 优先选择RSU附近的轨迹，同时考虑时长
            # 综合评分：时长越长越好，距离越近越好
            gv = self.good_vehicles.copy()
            gv['score'] = gv['duration_sec'] / (gv['mean_rsu_dist'] + 100)  # +100避免除零
            gv = gv.sort_values('score', ascending=False)
            selected_ids = gv.head(num_vehicles).index.tolist()
            print(f"[Synthesizer] Selected {len(selected_ids)} vehicles (prefer near RSU)")
        else:
            # 按时长排序
            selected_ids = self.good_vehicles.head(num_vehicles).index.tolist()
            print(f"[Synthesizer] Selected {len(selected_ids)} vehicles")
        
        return selected_ids
    
    def get_trajectory(self, vehicle_id: int) -> pd.DataFrame:
        """获取单辆车的轨迹数据"""
        traj = self.df[self.df['Vehicle_ID'] == vehicle_id].copy()
        traj = traj.sort_values('Global_Time')
        return traj
    
    def align_time(self, traj: pd.DataFrame) -> pd.DataFrame:
        """将轨迹时间对齐到t=0"""
        traj = traj.copy()
        start_time = traj['Global_Time'].min()
        traj['Aligned_Time'] = (traj['Global_Time'] - start_time) / 1000.0  # 转换为秒
        return traj
    
    def extend_trajectory_linear(
        self,
        traj: pd.DataFrame,
        target_len: int,
    ) -> pd.DataFrame:
        """
        线性外推补全轨迹
        
        Args:
            traj: 原始轨迹（已对齐时间）
            target_len: 目标长度（时间步数）
            
        Returns:
            补全后的轨迹
        """
        traj = traj.copy()
        
        # 获取最后几个点来估计速度和方向
        if len(traj) >= 2:
            last_points = traj.tail(min(5, len(traj)))
            dt = last_points['Aligned_Time'].diff().mean()
            if dt > 0:
                vx = last_points['Local_X'].diff().mean() / dt
                vy = last_points['Local_Y'].diff().mean() / dt
            else:
                vx, vy = 0, 0
        else:
            vx, vy = 0, 0
        
        # 获取当前轨迹的时间范围
        current_duration = traj['Aligned_Time'].max()
        last_row = traj.iloc[-1]
        
        # 生成补全点
        extended_rows = []
        for t in range(int(current_duration) + 1, target_len):
            dt_extend = t - current_duration
            new_row = {
                'Vehicle_ID': last_row['Vehicle_ID'],
                'Global_Time': last_row['Global_Time'] + dt_extend * 1000,
                'Local_X': last_row['Local_X'] + vx * dt_extend,
                'Local_Y': last_row['Local_Y'] + vy * dt_extend,
                'v_Vel': last_row['v_Vel'] if pd.notna(last_row['v_Vel']) else np.sqrt(vx**2 + vy**2),
                'v_Acc': 0,
                'Aligned_Time': t,
                'is_extended': True,
            }
            extended_rows.append(new_row)
        
        if extended_rows:
            traj['is_extended'] = False
            extended_df = pd.DataFrame(extended_rows)
            traj = pd.concat([traj, extended_df], ignore_index=True)
        
        return traj
    
    def resample_trajectory(
        self,
        traj: pd.DataFrame,
        target_len: int,
    ) -> pd.DataFrame:
        """
        重采样轨迹到目标长度（每秒一个点）
        
        Args:
            traj: 轨迹数据（已对齐时间）
            target_len: 目标长度
            
        Returns:
            重采样后的轨迹
        """
        # 创建目标时间点
        target_times = np.arange(target_len)
        
        # 插值
        resampled = pd.DataFrame({'Aligned_Time': target_times})
        
        for col in ['Local_X', 'Local_Y', 'v_Vel', 'v_Acc']:
            if col in traj.columns:
                valid_data = traj[['Aligned_Time', col]].dropna()
                if len(valid_data) >= 2:
                    resampled[col] = np.interp(
                        target_times,
                        valid_data['Aligned_Time'],
                        valid_data[col],
                    )
                else:
                    resampled[col] = traj[col].iloc[0] if len(traj) > 0 else 0
        
        resampled['Vehicle_ID'] = traj['Vehicle_ID'].iloc[0]
        
        return resampled
    
    def synthesize(
        self,
        num_vehicles: int,
        extend_mode: str = 'linear',
    ) -> Tuple[List[List[mobility]], float, float, float, float]:
        """
        合成多车轨迹
        
        Args:
            num_vehicles: 目标车辆数量
            extend_mode: 补全模式 ('linear', 'static', 'loop')
            
        Returns:
            (mobilities_list, min_x, max_x, min_y, max_y)
        """
        # 选择车辆
        selected_ids = self.select_trajectories(num_vehicles)
        
        all_mobilities = []
        all_x, all_y = [], []
        
        for vid in selected_ids:
            # 获取并对齐轨迹
            traj = self.get_trajectory(vid)
            traj = self.align_time(traj)
            
            # 补全轨迹
            if extend_mode == 'linear':
                traj = self.extend_trajectory_linear(traj, self.target_duration)
            
            # 重采样到每秒一个点
            traj = self.resample_trajectory(traj, self.target_duration)
            
            # 转换为mobility对象列表
            mobilities = []
            for _, row in traj.iterrows():
                m = mobility(
                    x=float(row['Local_X']),
                    y=float(row['Local_Y']),
                    speed=float(row['v_Vel']) if pd.notna(row['v_Vel']) else 0,
                    acceleration=float(row['v_Acc']) if pd.notna(row.get('v_Acc', np.nan)) else 0,
                    direction=0,
                    time=int(row['Aligned_Time']),
                )
                mobilities.append(m)
                all_x.append(m.get_x())
                all_y.append(m.get_y())
            
            all_mobilities.append(mobilities)
        
        # 计算地图范围
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        
        print(f"[Synthesizer] Synthesized {len(all_mobilities)} vehicle trajectories")
        print(f"[Synthesizer] Map range: x=[{min_x:.0f}, {max_x:.0f}], y=[{min_y:.0f}, {max_y:.0f}]")
        
        return all_mobilities, min_x, max_x, min_y, max_y
    
    def get_statistics(self) -> dict:
        """获取合成器统计信息"""
        return {
            'total_points': len(self.df),
            'total_vehicles': self.df['Vehicle_ID'].nunique(),
            'good_vehicles': len(self.good_vehicles),
            'vehicles_100s_plus': (self.good_vehicles['duration_sec'] >= 100).sum(),
            'vehicles_30s_plus': (self.good_vehicles['duration_sec'] >= 30).sum(),
        }
