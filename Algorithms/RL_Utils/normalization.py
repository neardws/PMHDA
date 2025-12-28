"""
State and Reward Normalization Utilities
"""

import numpy as np
from typing import Optional, Tuple


class RunningMeanStd:
    """
    Tracks the running mean and standard deviation of a data stream.
    Uses Welford's online algorithm for numerical stability.
    """

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = ()):
        """
        Initialize running statistics.

        Args:
            epsilon: Small constant to avoid division by zero
            shape: Shape of the data
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        """
        Update statistics with new data.

        Args:
            x: New data point or batch
        """
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean: np.ndarray,
                           batch_var: np.ndarray, batch_count: int) -> None:
        """
        Update from batch statistics.
        """
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = M2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = total_count


class Normalizer:
    """
    Normalizes observations and rewards using running statistics.
    """

    def __init__(self, input_shape: Tuple[int, ...], epsilon: float = 1e-8,
                 clip_range: float = 10.0):
        """
        Initialize normalizer.

        Args:
            input_shape: Shape of input data
            epsilon: Small constant for numerical stability
            clip_range: Range to clip normalized values
        """
        self.running_stats = RunningMeanStd(shape=input_shape)
        self.epsilon = epsilon
        self.clip_range = clip_range

    def normalize(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        """
        Normalize input data.

        Args:
            x: Input data
            update: Whether to update running statistics

        Returns:
            Normalized data
        """
        if update:
            self.running_stats.update(x)

        normalized = (x - self.running_stats.mean) / np.sqrt(
            self.running_stats.var + self.epsilon
        )

        if self.clip_range is not None:
            normalized = np.clip(normalized, -self.clip_range, self.clip_range)

        return normalized

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """
        Denormalize data back to original scale.

        Args:
            x: Normalized data

        Returns:
            Denormalized data
        """
        return x * np.sqrt(self.running_stats.var + self.epsilon) + self.running_stats.mean

    def get_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current mean and std."""
        return self.running_stats.mean, np.sqrt(self.running_stats.var)


class RewardScaler:
    """
    Scales rewards using running statistics.
    Useful for stabilizing training with varying reward magnitudes.
    """

    def __init__(self, gamma: float = 0.99, epsilon: float = 1e-8):
        """
        Initialize reward scaler.

        Args:
            gamma: Discount factor for return normalization
            epsilon: Small constant for numerical stability
        """
        self.gamma = gamma
        self.epsilon = epsilon
        self.running_stats = RunningMeanStd(shape=())
        self.returns = 0.0

    def scale(self, reward: float, update: bool = True) -> float:
        """
        Scale a single reward.

        Args:
            reward: Raw reward
            update: Whether to update statistics

        Returns:
            Scaled reward
        """
        self.returns = self.returns * self.gamma + reward

        if update:
            self.running_stats.update(np.array([self.returns]))

        return reward / np.sqrt(self.running_stats.var + self.epsilon)

    def reset_returns(self) -> None:
        """Reset the accumulated returns (call at episode end)."""
        self.returns = 0.0


class ObservationNormalizer:
    """
    Comprehensive observation normalizer for vehicular edge computing.
    Handles different types of features with appropriate normalization strategies.
    """

    def __init__(self, obs_shape: Tuple[int, ...]):
        """
        Initialize observation normalizer.

        Args:
            obs_shape: Shape of observation space
        """
        self.obs_shape = obs_shape
        self.normalizer = Normalizer(obs_shape)

        # Feature ranges for clipping (can be customized)
        self.feature_ranges = {
            'position': (-np.inf, np.inf),  # Will be normalized
            'computing': (0, np.inf),  # Computing capability
            'storage': (0, np.inf),  # Storage
            'channel': (-np.inf, 0),  # Channel gain (dB)
            'distance': (0, np.inf),  # Distance
        }

    def normalize(self, obs: np.ndarray, update: bool = True) -> np.ndarray:
        """
        Normalize observation.

        Args:
            obs: Raw observation
            update: Whether to update statistics

        Returns:
            Normalized observation
        """
        return self.normalizer.normalize(obs, update=update)

    def denormalize(self, obs: np.ndarray) -> np.ndarray:
        """Denormalize observation."""
        return self.normalizer.denormalize(obs)


class MultiAgentNormalizer:
    """
    Normalizer for multi-agent observations.
    Maintains separate normalizers for different agent types.
    """

    def __init__(self, vehicle_obs_shape: Tuple[int, ...],
                 edge_obs_shape: Tuple[int, ...]):
        """
        Initialize multi-agent normalizer.

        Args:
            vehicle_obs_shape: Vehicle observation shape
            edge_obs_shape: Edge observation shape
        """
        self.vehicle_normalizer = Normalizer(vehicle_obs_shape)
        self.edge_normalizer = Normalizer(edge_obs_shape)

    def normalize_vehicle(self, obs: np.ndarray, update: bool = True) -> np.ndarray:
        """Normalize vehicle observation."""
        return self.vehicle_normalizer.normalize(obs, update=update)

    def normalize_edge(self, obs: np.ndarray, update: bool = True) -> np.ndarray:
        """Normalize edge observation."""
        return self.edge_normalizer.normalize(obs, update=update)

    def denormalize_vehicle(self, obs: np.ndarray) -> np.ndarray:
        """Denormalize vehicle observation."""
        return self.vehicle_normalizer.denormalize(obs)

    def denormalize_edge(self, obs: np.ndarray) -> np.ndarray:
        """Denormalize edge observation."""
        return self.edge_normalizer.denormalize(obs)
