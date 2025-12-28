"""
Logging and Monitoring Utilities for RL Training
"""

import os
import json
import time
from typing import Dict, Any, Optional, List
from collections import defaultdict, deque
import numpy as np
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """
    Comprehensive logger for RL training.
    Supports console logging, file logging, and TensorBoard.
    """

    def __init__(self, log_dir: str, experiment_name: str,
                 use_tensorboard: bool = True):
        """
        Initialize logger.

        Args:
            log_dir: Directory for logs
            experiment_name: Name of the experiment
            use_tensorboard: Whether to use TensorBoard
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard

        # Create directories
        os.makedirs(log_dir, exist_ok=True)

        # Initialize TensorBoard
        if use_tensorboard:
            tensorboard_dir = os.path.join(log_dir, 'tensorboard', experiment_name)
            self.writer = SummaryWriter(tensorboard_dir)
        else:
            self.writer = None

        # Metrics storage
        self.metrics = defaultdict(list)
        self.episode_metrics = defaultdict(list)

        # Timing
        self.start_time = time.time()
        self.episode_start_time = time.time()

        # Log file
        self.log_file = os.path.join(log_dir, f'{experiment_name}.log')

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """
        Log a scalar value.

        Args:
            tag: Name of the metric
            value: Metric value
            step: Training step
        """
        self.metrics[tag].append((step, value))

        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag_dict: Dict[str, float], step: int) -> None:
        """
        Log multiple scalar values.

        Args:
            tag_dict: Dictionary of metric names and values
            step: Training step
        """
        for tag, value in tag_dict.items():
            self.log_scalar(tag, value, step)

    def log_episode(self, episode: int, metrics: Dict[str, Any]) -> None:
        """
        Log episode-level metrics.

        Args:
            episode: Episode number
            metrics: Dictionary of metrics
        """
        for key, value in metrics.items():
            self.episode_metrics[key].append((episode, value))

            if self.writer:
                self.writer.add_scalar(f'Episode/{key}', value, episode)

    def log_text(self, message: str, print_console: bool = True) -> None:
        """
        Log text message.

        Args:
            message: Message to log
            print_console: Whether to print to console
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        log_message = f'[{timestamp}] {message}'

        if print_console:
            print(log_message)

        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')

    def log_hyperparameters(self, hparams: Dict[str, Any]) -> None:
        """
        Log hyperparameters.

        Args:
            hparams: Dictionary of hyperparameters
        """
        # Save to JSON
        hparam_file = os.path.join(self.log_dir, f'{self.experiment_name}_hparams.json')
        with open(hparam_file, 'w') as f:
            json.dump(hparams, f, indent=4)

        # Log to TensorBoard
        if self.writer:
            hparam_str = '\n'.join([f'{k}: {v}' for k, v in hparams.items()])
            self.writer.add_text('Hyperparameters', hparam_str)

        # Log to console
        self.log_text('Hyperparameters:')
        for key, value in hparams.items():
            self.log_text(f'  {key}: {value}')

    def get_elapsed_time(self) -> float:
        """Get elapsed time since logger initialization."""
        return time.time() - self.start_time

    def get_episode_time(self) -> float:
        """Get time since episode start."""
        return time.time() - self.episode_start_time

    def reset_episode_timer(self) -> None:
        """Reset episode timer."""
        self.episode_start_time = time.time()

    def close(self) -> None:
        """Close logger and save final metrics."""
        if self.writer:
            self.writer.close()

        # Save metrics to JSON
        metrics_file = os.path.join(self.log_dir, f'{self.experiment_name}_metrics.json')
        metrics_dict = {
            'scalar_metrics': dict(self.metrics),
            'episode_metrics': dict(self.episode_metrics)
        }

        with open(metrics_file, 'w') as f:
            json.dump(metrics_dict, f, indent=4)


class MetricsTracker:
    """
    Tracks and computes statistics for RL metrics.
    """

    def __init__(self, window_size: int = 100):
        """
        Initialize metrics tracker.

        Args:
            window_size: Window size for computing moving averages
        """
        self.window_size = window_size
        self.metrics = defaultdict(lambda: deque(maxlen=window_size))

    def add(self, name: str, value: float) -> None:
        """
        Add a metric value.

        Args:
            name: Metric name
            value: Metric value
        """
        self.metrics[name].append(value)

    def get_mean(self, name: str) -> Optional[float]:
        """Get mean of a metric."""
        if name in self.metrics and len(self.metrics[name]) > 0:
            return np.mean(self.metrics[name])
        return None

    def get_std(self, name: str) -> Optional[float]:
        """Get standard deviation of a metric."""
        if name in self.metrics and len(self.metrics[name]) > 0:
            return np.std(self.metrics[name])
        return None

    def get_last(self, name: str) -> Optional[float]:
        """Get last value of a metric."""
        if name in self.metrics and len(self.metrics[name]) > 0:
            return self.metrics[name][-1]
        return None

    def get_stats(self, name: str) -> Dict[str, float]:
        """
        Get statistics for a metric.

        Returns:
            Dictionary with mean, std, min, max
        """
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return {}

        values = list(self.metrics[name])
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'last': values[-1]
        }

    def reset(self, name: Optional[str] = None) -> None:
        """
        Reset metrics.

        Args:
            name: Metric name to reset, or None to reset all
        """
        if name is None:
            self.metrics.clear()
        elif name in self.metrics:
            self.metrics[name].clear()


class TrainingMonitor:
    """
    Monitors training progress and provides early stopping.
    """

    def __init__(self, patience: int = 50, min_delta: float = 0.0):
        """
        Initialize training monitor.

        Args:
            patience: Number of episodes to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = -np.inf
        self.counter = 0
        self.should_stop = False

    def update(self, value: float) -> bool:
        """
        Update monitor with new value.

        Args:
            value: Metric value to monitor (higher is better)

        Returns:
            True if training should stop
        """
        if value > self.best_value + self.min_delta:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def reset(self) -> None:
        """Reset monitor."""
        self.best_value = -np.inf
        self.counter = 0
        self.should_stop = False
