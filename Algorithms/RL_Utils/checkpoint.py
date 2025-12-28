"""
Model Checkpoint Management
"""

import os
import torch
import pickle
from typing import Dict, Any, Optional
import shutil


class CheckpointManager:
    """
    Manages saving and loading of model checkpoints.
    """

    def __init__(self, checkpoint_dir: str, max_keep: int = 5):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            max_keep: Maximum number of checkpoints to keep
        """
        self.checkpoint_dir = checkpoint_dir
        self.max_keep = max_keep
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.checkpoints = []

    def save(self, model_state: Dict[str, Any], episode: int,
             is_best: bool = False, metadata: Optional[Dict] = None) -> str:
        """
        Save a checkpoint.

        Args:
            model_state: Dictionary containing model states
            episode: Current episode number
            is_best: Whether this is the best model so far
            metadata: Additional metadata to save

        Returns:
            Path to saved checkpoint
        """
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f'checkpoint_episode_{episode}.pt'
        )

        checkpoint = {
            'episode': episode,
            'model_state': model_state,
            'metadata': metadata or {}
        }

        torch.save(checkpoint, checkpoint_path)
        self.checkpoints.append(checkpoint_path)

        # Save as best if specified
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            shutil.copy(checkpoint_path, best_path)

        # Remove old checkpoints
        self._cleanup_checkpoints()

        return checkpoint_path

    def load(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Checkpoint dictionary
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

        checkpoint = torch.load(checkpoint_path)
        return checkpoint

    def load_best(self) -> Optional[Dict[str, Any]]:
        """
        Load the best model.

        Returns:
            Best model checkpoint or None if not found
        """
        best_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
        if os.path.exists(best_path):
            return self.load(best_path)
        return None

    def load_latest(self) -> Optional[Dict[str, Any]]:
        """
        Load the latest checkpoint.

        Returns:
            Latest checkpoint or None if no checkpoints exist
        """
        if not self.checkpoints:
            return None

        latest_path = self.checkpoints[-1]
        return self.load(latest_path)

    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints to maintain max_keep."""
        while len(self.checkpoints) > self.max_keep:
            old_checkpoint = self.checkpoints.pop(0)
            if os.path.exists(old_checkpoint):
                os.remove(old_checkpoint)

    def list_checkpoints(self) -> list:
        """List all available checkpoints."""
        return self.checkpoints.copy()


class ExperimentSaver:
    """
    Saves experiment results and configurations.
    """

    def __init__(self, save_dir: str):
        """
        Initialize experiment saver.

        Args:
            save_dir: Directory to save experiments
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def save_config(self, config: Dict[str, Any], filename: str = 'config.pkl') -> None:
        """
        Save experiment configuration.

        Args:
            config: Configuration dictionary
            filename: Name of config file
        """
        config_path = os.path.join(self.save_dir, filename)
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)

    def save_results(self, results: Dict[str, Any], filename: str = 'results.pkl') -> None:
        """
        Save experiment results.

        Args:
            results: Results dictionary
            filename: Name of results file
        """
        results_path = os.path.join(self.save_dir, filename)
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)

    def load_config(self, filename: str = 'config.pkl') -> Dict[str, Any]:
        """Load experiment configuration."""
        config_path = os.path.join(self.save_dir, filename)
        with open(config_path, 'rb') as f:
            return pickle.load(f)

    def load_results(self, filename: str = 'results.pkl') -> Dict[str, Any]:
        """Load experiment results."""
        results_path = os.path.join(self.save_dir, filename)
        with open(results_path, 'rb') as f:
            return pickle.load(f)
