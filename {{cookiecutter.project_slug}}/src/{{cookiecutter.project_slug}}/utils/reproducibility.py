"""Reproducibility utilities for consistent experiment results."""

import os
import random
from typing import Optional

import numpy as np

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
        deterministic: Whether to use deterministic algorithms.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.

    Args:
        device: Device specification ('auto', 'cpu', 'cuda', 'cuda:0', etc.)

    Returns:
        torch.device instance.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")

    return torch.device(device)
{%- elif cookiecutter.ml_framework == "tensorflow" %}
import tensorflow as tf


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
        deterministic: Whether to use deterministic algorithms.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    if deterministic:
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        os.environ["TF_CUDNN_DETERMINISTIC"] = "1"


def get_device(device: str = "auto") -> str:
    """Get the appropriate device for computation.

    Args:
        device: Device specification ('auto', 'cpu', 'gpu')

    Returns:
        Device string.
    """
    if device == "auto":
        gpus = tf.config.list_physical_devices("GPU")
        return "/GPU:0" if gpus else "/CPU:0"

    return device
{%- else %}


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
        deterministic: Not used for sklearn, kept for API consistency.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def get_device(device: str = "auto") -> str:
    """Get the appropriate device for computation.

    Args:
        device: Device specification (not used for sklearn).

    Returns:
        Device string (always 'cpu' for sklearn).
    """
    return "cpu"
{%- endif %}


class SeedContext:
    """Context manager for temporary seed setting."""

    def __init__(self, seed: int):
        """Initialize with seed value.

        Args:
            seed: Seed to use within context.
        """
        self.seed = seed
        self.states: dict = {}

    def __enter__(self) -> "SeedContext":
        """Enter context and save current random states."""
        self.states["random"] = random.getstate()
        self.states["numpy"] = np.random.get_state()
{%- if cookiecutter.ml_framework == "pytorch" %}
        self.states["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            self.states["cuda"] = torch.cuda.get_rng_state_all()
{%- endif %}
        set_seed(self.seed)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context and restore random states."""
        random.setstate(self.states["random"])
        np.random.set_state(self.states["numpy"])
{%- if cookiecutter.ml_framework == "pytorch" %}
        torch.set_rng_state(self.states["torch"])
        if torch.cuda.is_available() and "cuda" in self.states:
            torch.cuda.set_rng_state_all(self.states["cuda"])
{%- endif %}
