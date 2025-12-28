"""
V2X Data Manager for loading and querying real V2X communication data.

This module manages V2AIX measured communication data and provides query interfaces
for obtaining real transmission latency instead of theoretical calculations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from enum import Enum
from dataclasses import dataclass


class LinkType(Enum):
    """V2X communication link types"""
    V2V = "v2v"       # Vehicle-to-Vehicle
    V2I = "v2i"       # Vehicle-to-Infrastructure (RSU/Edge)
    I2I = "i2i"       # Infrastructure-to-Infrastructure (wired)
    I2C = "i2c"       # Infrastructure-to-Cloud (wired)


@dataclass
class V2XRecord:
    """Single V2X communication record"""
    timestamp_ms: int
    sender_id: int
    receiver_id: int
    link_type: LinkType
    measured_latency_ms: float
    data_size_mb: float
    rssi_dbm: Optional[float] = None
    
    def get_transmission_time_seconds(self) -> float:
        """Return transmission time in seconds"""
        return self.measured_latency_ms / 1000.0
    
    def estimate_transmission_rate_bps(self) -> float:
        """Estimate transmission rate from measured data"""
        if self.measured_latency_ms > 0:
            bits = self.data_size_mb * 8 * 1024 * 1024
            return bits / (self.measured_latency_ms / 1000.0)
        return 0.0


@dataclass
class V2XStatistics:
    """V2X communication statistics for a time window"""
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    std_latency_ms: float
    avg_rssi_dbm: Optional[float]
    total_bytes: int
    message_count: int
    estimated_avg_rate_bps: float


class V2XDataManager:
    """
    Manager for V2AIX measured communication data.
    
    Loads v2x_communications.csv and provides query interfaces for:
    - Looking up measured latency by (sender, receiver, timestamp)
    - Computing communication statistics
    - Estimating transmission rates from real data
    """
    
    def __init__(
        self,
        v2x_csv_path: str,
        edge_nodes_csv_path: Optional[str] = None
    ):
        """
        Initialize V2X data manager.
        
        Args:
            v2x_csv_path: Path to v2x_communications.csv
            edge_nodes_csv_path: Optional path to edge_nodes.csv
        """
        self._v2x_path = Path(v2x_csv_path)
        self._edge_path = Path(edge_nodes_csv_path) if edge_nodes_csv_path else None
        
        self._df: Optional[pd.DataFrame] = None
        self._edge_df: Optional[pd.DataFrame] = None
        self._stats_cache: Dict = {}
        
        self._load_data()
    
    def _load_data(self):
        """Load V2X communication data"""
        if not self._v2x_path.exists():
            raise FileNotFoundError(f"V2X data file not found: {self._v2x_path}")
        
        self._df = pd.read_csv(self._v2x_path)
        
        # Create time bucket for faster queries (1 second buckets)
        self._df['time_bucket'] = (self._df['Timestamp'] / 1000).astype(int)
        
        # Filter records with valid latency
        self._valid_latency_df = self._df[self._df['Measured_Latency'].notna()].copy()
        
        # Compute statistics
        total = len(self._df)
        valid = len(self._valid_latency_df)
        self._stats_cache['total_records'] = total
        self._stats_cache['valid_latency_count'] = valid
        self._stats_cache['valid_latency_ratio'] = valid / total if total > 0 else 0
        
        if valid > 0:
            self._stats_cache['avg_latency_ms'] = self._valid_latency_df['Measured_Latency'].mean()
            self._stats_cache['std_latency_ms'] = self._valid_latency_df['Measured_Latency'].std()
            self._stats_cache['min_latency_ms'] = self._valid_latency_df['Measured_Latency'].min()
            self._stats_cache['max_latency_ms'] = self._valid_latency_df['Measured_Latency'].max()
        
        # Load edge nodes if provided
        if self._edge_path and self._edge_path.exists():
            self._edge_df = pd.read_csv(self._edge_path)
    
    def get_statistics(self) -> Dict:
        """Return overall statistics"""
        return self._stats_cache.copy()
    
    def query_latency(
        self,
        sender_id: int,
        receiver_id: int,
        timestamp_sec: int,
        link_type: LinkType = LinkType.V2V,
        tolerance_sec: int = 2
    ) -> Optional[V2XRecord]:
        """
        Query measured latency for a specific communication link.
        
        Args:
            sender_id: Sender vehicle/node ID
            receiver_id: Receiver vehicle/node ID
            timestamp_sec: Query timestamp in seconds
            link_type: Type of communication link
            tolerance_sec: Time window tolerance (±seconds)
        
        Returns:
            V2XRecord if found, None otherwise
        """
        if self._valid_latency_df is None or len(self._valid_latency_df) == 0:
            return None
        
        # Query within time window
        mask = (
            (self._valid_latency_df['TX_Vehicle_ID'] == sender_id) &
            (abs(self._valid_latency_df['time_bucket'] - timestamp_sec) <= tolerance_sec)
        )
        
        # For V2I, check receiver is edge node
        if link_type == LinkType.V2I:
            mask &= (self._valid_latency_df['RX_Type'] == 'edge')
        else:
            mask &= (self._valid_latency_df['RX_ID'] == receiver_id)
        
        matches = self._valid_latency_df[mask]
        
        if matches.empty:
            return None
        
        # Return closest match by timestamp
        closest_idx = (matches['Timestamp'] - timestamp_sec * 1000).abs().idxmin()
        row = matches.loc[closest_idx]
        
        return V2XRecord(
            timestamp_ms=int(row['Timestamp']),
            sender_id=int(row['TX_Vehicle_ID']),
            receiver_id=int(row['RX_ID']),
            link_type=link_type,
            measured_latency_ms=float(row['Measured_Latency']),
            data_size_mb=float(row['Data_Size']),
            rssi_dbm=float(row['RSSI']) if pd.notna(row.get('RSSI')) else None
        )
    
    def query_latency_by_distance(
        self,
        sender_id: int,
        timestamp_sec: int,
        distance_m: float,
        link_type: LinkType = LinkType.V2V,
        tolerance_sec: int = 2
    ) -> Optional[V2XRecord]:
        """
        Query latency using statistical model based on distance.
        
        When exact match is not found, estimate latency from historical data
        using distance-based correlation.
        
        Args:
            sender_id: Sender vehicle ID
            timestamp_sec: Query timestamp
            distance_m: Distance between sender and receiver in meters
            link_type: Link type
            tolerance_sec: Time tolerance
        
        Returns:
            V2XRecord with estimated latency, or None
        """
        # First try exact query
        record = self.query_latency(sender_id, 0, timestamp_sec, link_type, tolerance_sec)
        if record:
            return record
        
        # Fall back to statistical estimation
        if 'avg_latency_ms' not in self._stats_cache:
            return None
        
        # Simple distance-based latency model
        # Base latency + propagation delay (speed of light ~3e8 m/s, but wireless is slower)
        base_latency = self._stats_cache['avg_latency_ms']
        propagation_delay_ms = distance_m / 300000.0  # ~1ms per 300km
        
        estimated_latency = base_latency + propagation_delay_ms
        
        return V2XRecord(
            timestamp_ms=timestamp_sec * 1000,
            sender_id=sender_id,
            receiver_id=0,
            link_type=link_type,
            measured_latency_ms=estimated_latency,
            data_size_mb=self._df['Data_Size'].mean() if len(self._df) > 0 else 0.001,
            rssi_dbm=None
        )
    
    def get_statistics_at_time(
        self,
        timestamp_sec: int,
        window_sec: int = 5
    ) -> V2XStatistics:
        """
        Get communication statistics for a time window.
        
        Args:
            timestamp_sec: Center timestamp in seconds
            window_sec: Window size (±seconds)
        
        Returns:
            V2XStatistics for the time window
        """
        if self._valid_latency_df is None or len(self._valid_latency_df) == 0:
            return V2XStatistics(0, 0, 0, 0, None, 0, 0, 0)
        
        mask = abs(self._valid_latency_df['time_bucket'] - timestamp_sec) <= window_sec
        window_data = self._valid_latency_df[mask]
        
        if window_data.empty:
            return V2XStatistics(0, 0, 0, 0, None, 0, 0, 0)
        
        latencies = window_data['Measured_Latency']
        
        # Estimate average rate
        valid_rate = window_data[window_data['Measured_Latency'] > 0]
        if len(valid_rate) > 0:
            rates = (valid_rate['Data_Size'] * 8 * 1024 * 1024) / (valid_rate['Measured_Latency'] / 1000)
            avg_rate = rates.mean()
        else:
            avg_rate = 0
        
        return V2XStatistics(
            avg_latency_ms=float(latencies.mean()),
            min_latency_ms=float(latencies.min()),
            max_latency_ms=float(latencies.max()),
            std_latency_ms=float(latencies.std()),
            avg_rssi_dbm=float(window_data['RSSI'].mean()) if 'RSSI' in window_data and window_data['RSSI'].notna().any() else None,
            total_bytes=int(window_data['Data_Size'].sum() * 1024 * 1024),
            message_count=len(window_data),
            estimated_avg_rate_bps=float(avg_rate)
        )
    
    def get_edge_node_positions(self) -> Optional[pd.DataFrame]:
        """Return edge node positions if loaded"""
        return self._edge_df
    
    def get_edge_node_by_id(self, edge_id: int) -> Optional[Dict]:
        """Get edge node info by ID"""
        if self._edge_df is None:
            return None
        
        matches = self._edge_df[self._edge_df['Edge_ID'] == edge_id]
        if matches.empty:
            return None
        
        row = matches.iloc[0]
        return {
            'id': int(row['Edge_ID']),
            'name': row['Name'],
            'x': float(row['Local_X']),
            'y': float(row['Local_Y']),
            'lat': float(row['Latitude']),
            'lon': float(row['Longitude']),
            'comm_range': float(row['Communication_Range'])
        }
    
    def estimate_transmission_time(
        self,
        data_size_mb: float,
        sender_id: int,
        receiver_id: int,
        timestamp_sec: int,
        link_type: LinkType = LinkType.V2V,
        fallback_rate_bps: Optional[float] = None
    ) -> float:
        """
        Estimate transmission time using measured data.
        
        Args:
            data_size_mb: Data size to transmit in MB
            sender_id: Sender ID
            receiver_id: Receiver ID
            timestamp_sec: Current timestamp
            link_type: Link type
            fallback_rate_bps: Fallback transmission rate if no measured data
        
        Returns:
            Estimated transmission time in seconds
        """
        # Try to find measured record
        record = self.query_latency(sender_id, receiver_id, timestamp_sec, link_type)
        
        if record and record.measured_latency_ms > 0:
            # Estimate rate from measured data and scale by data size
            measured_rate = record.estimate_transmission_rate_bps()
            if measured_rate > 0:
                bits = data_size_mb * 8 * 1024 * 1024
                return bits / measured_rate
            else:
                # Direct latency scaling
                scale = data_size_mb / record.data_size_mb if record.data_size_mb > 0 else 1.0
                return record.get_transmission_time_seconds() * scale
        
        # Use window statistics
        stats = self.get_statistics_at_time(timestamp_sec)
        if stats.estimated_avg_rate_bps > 0:
            bits = data_size_mb * 8 * 1024 * 1024
            return bits / stats.estimated_avg_rate_bps
        
        # Fall back to provided rate
        if fallback_rate_bps and fallback_rate_bps > 0:
            bits = data_size_mb * 8 * 1024 * 1024
            return bits / fallback_rate_bps
        
        # Default: use average latency as rough estimate
        if 'avg_latency_ms' in self._stats_cache:
            return self._stats_cache['avg_latency_ms'] / 1000.0
        
        return 0.1  # Default 100ms


# Convenience function for loading
def load_v2x_data(
    v2x_path: str,
    edge_path: Optional[str] = None
) -> Optional[V2XDataManager]:
    """
    Load V2X data manager.
    
    Args:
        v2x_path: Path to v2x_communications.csv
        edge_path: Optional path to edge_nodes.csv
    
    Returns:
        V2XDataManager instance, or None if files not found
    """
    try:
        return V2XDataManager(v2x_path, edge_path)
    except FileNotFoundError as e:
        print(f"Warning: Could not load V2X data: {e}")
        return None
