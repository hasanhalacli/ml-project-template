"""Base model class for all models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """Abstract base class for all PyTorch models."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize base model.

        Args:
            config: Model configuration dictionary.
        """
        super().__init__()
        self.config = config or {}

    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor.
            **kwargs: Additional arguments.

        Returns:
            Output tensor.
        """
        pass

    def get_num_parameters(self, trainable_only: bool = False) -> int:
        """Get number of model parameters.

        Args:
            trainable_only: Only count trainable parameters.

        Returns:
            Number of parameters.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def freeze(self) -> None:
        """Freeze all model parameters."""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """Unfreeze all model parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def freeze_except(self, layer_names: list[str]) -> None:
        """Freeze all parameters except specified layers.

        Args:
            layer_names: Names of layers to keep trainable.
        """
        for name, param in self.named_parameters():
            param.requires_grad = any(ln in name for ln in layer_names)

    def get_device(self) -> torch.device:
        """Get the device model is on.

        Returns:
            Device of first parameter.
        """
        return next(self.parameters()).device

    def save(self, path: str) -> None:
        """Save model state dict.

        Args:
            path: Path to save model.
        """
        torch.save(self.state_dict(), path)

    def load(self, path: str, strict: bool = True) -> None:
        """Load model state dict.

        Args:
            path: Path to load model from.
            strict: Whether to strictly enforce state dict keys match.
        """
        state_dict = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict, strict=strict)

    def summary(self) -> str:
        """Get model summary string.

        Returns:
            Summary of model architecture and parameters.
        """
        total = self.get_num_parameters()
        trainable = self.get_num_parameters(trainable_only=True)

        lines = [
            f"Model: {self.__class__.__name__}",
            f"Total parameters: {total:,}",
            f"Trainable parameters: {trainable:,}",
            f"Frozen parameters: {total - trainable:,}",
        ]

        return "\n".join(lines)


class MLP(BaseModel):
    """Simple Multi-Layer Perceptron for demonstration."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        output_size: int = 10,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize MLP.

        Args:
            input_size: Input feature dimension.
            hidden_size: Hidden layer dimension.
            output_size: Output dimension (number of classes).
            num_layers: Number of hidden layers.
            dropout: Dropout probability.
            activation: Activation function ('relu', 'gelu', 'tanh').
            config: Additional configuration.
        """
        super().__init__(config)

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Build layers
        layers = []

        # Input layer
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(self._get_activation(activation))
        layers.append(nn.Dropout(dropout))

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(self._get_activation(activation))
            layers.append(nn.Dropout(dropout))

        # Output layer
        layers.append(nn.Linear(hidden_size, output_size))

        self.layers = nn.Sequential(*layers)

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation module by name."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name.lower(), nn.ReLU())

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, input_size).

        Returns:
            Output tensor of shape (batch, output_size).
        """
        return self.layers(x)
{%- else %}


class BaseModel(ABC):
    """Abstract base class for models."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize base model.

        Args:
            config: Model configuration dictionary.
        """
        self.config = config or {}

    @abstractmethod
    def fit(self, X, y, **kwargs):
        """Fit the model."""
        pass

    @abstractmethod
    def predict(self, X, **kwargs):
        """Make predictions."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model."""
        pass
{%- endif %}
