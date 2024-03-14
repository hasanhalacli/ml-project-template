"""Data transformation utilities."""

from typing import Any, Callable, List, Optional, Union

import numpy as np

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch


class Compose:
    """Compose multiple transforms together."""

    def __init__(self, transforms: List[Callable]):
        """Initialize with list of transforms.

        Args:
            transforms: List of transform callables.
        """
        self.transforms = transforms

    def __call__(self, x: Any) -> Any:
        """Apply transforms sequentially."""
        for t in self.transforms:
            x = t(x)
        return x


class ToTensor:
    """Convert numpy array to PyTorch tensor."""

    def __init__(self, dtype: torch.dtype = torch.float32):
        """Initialize with target dtype.

        Args:
            dtype: Target tensor dtype.
        """
        self.dtype = dtype

    def __call__(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert to tensor."""
        if isinstance(x, torch.Tensor):
            return x.to(self.dtype)
        return torch.tensor(x, dtype=self.dtype)


class Normalize:
    """Normalize features using mean and std."""

    def __init__(
        self,
        mean: Optional[Union[float, List[float]]] = None,
        std: Optional[Union[float, List[float]]] = None,
    ):
        """Initialize normalization.

        Args:
            mean: Mean for normalization. If None, computed from data.
            std: Std for normalization. If None, computed from data.
        """
        self.mean = mean
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize tensor."""
        if self.mean is None or self.std is None:
            return (x - x.mean()) / (x.std() + 1e-8)

        mean = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.tensor(self.std, dtype=x.dtype, device=x.device)

        return (x - mean) / (std + 1e-8)


class RandomNoise:
    """Add random Gaussian noise."""

    def __init__(self, std: float = 0.1):
        """Initialize with noise std.

        Args:
            std: Standard deviation of noise.
        """
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Add noise to tensor."""
        noise = torch.randn_like(x) * self.std
        return x + noise


class Clamp:
    """Clamp values to a range."""

    def __init__(self, min_val: float = 0.0, max_val: float = 1.0):
        """Initialize clamping range.

        Args:
            min_val: Minimum value.
            max_val: Maximum value.
        """
        self.min_val = min_val
        self.max_val = max_val

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Clamp tensor values."""
        return torch.clamp(x, self.min_val, self.max_val)
{%- else %}


class Compose:
    """Compose multiple transforms."""

    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, x: Any) -> Any:
        for t in self.transforms:
            x = t(x)
        return x


class ToTensor:
    """Convert to numpy array."""

    def __init__(self, dtype=np.float32):
        self.dtype = dtype

    def __call__(self, x: Any) -> np.ndarray:
        return np.array(x, dtype=self.dtype)


class Normalize:
    """Normalize features."""

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return (x - x.mean()) / (x.std() + 1e-8)
        return (x - self.mean) / (self.std + 1e-8)
{%- endif %}
