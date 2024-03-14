"""Configuration management utilities."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        return {}

    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    return config


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """Merge multiple configuration dictionaries.

    Later configs override earlier ones. Nested dicts are merged recursively.

    Args:
        *configs: Configuration dictionaries to merge.

    Returns:
        Merged configuration dictionary.
    """
    result: Dict[str, Any] = {}

    for config in configs:
        for key, value in config.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = merge_configs(result[key], value)
            else:
                result[key] = value

    return result


@dataclass
class DataConfig:
    """Data configuration."""

    train_path: str = "data/train"
    val_path: str = "data/val"
    test_path: str = "data/test"
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class ModelConfig:
    """Model configuration."""

    name: str = "default"
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.1


@dataclass
class TrainingConfig:
    """Training configuration."""

    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    use_amp: bool = True
    early_stopping_patience: int = 5
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 100


@dataclass
class Config:
    """Main configuration container."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 42
    device: str = "auto"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file.

        Returns:
            Config instance.
        """
        raw_config = load_config(path)

        data_config = DataConfig(**raw_config.get("data", {}))
        model_config = ModelConfig(**raw_config.get("model", {}))
        training_config = TrainingConfig(**raw_config.get("training", {}))

        return cls(
            data=data_config,
            model=model_config,
            training=training_config,
            seed=raw_config.get("seed", 42),
            device=raw_config.get("device", "auto"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.

        Returns:
            Configuration as dictionary.
        """
        return {
            "data": self.data.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "seed": self.seed,
            "device": self.device,
        }


def get_env_var(
    name: str,
    default: Any = None,
    var_type: type = str,
    required: bool = False,
) -> Any:
    """Get environment variable with type conversion.

    Args:
        name: Environment variable name.
        default: Default value if not set.
        var_type: Type to convert value to.
        required: Whether the variable is required.

    Returns:
        Environment variable value.

    Raises:
        ValueError: If required variable is not set.
    """
    load_dotenv()

    value = os.getenv(name)

    if value is None:
        if required:
            raise ValueError(f"Required environment variable {name} is not set")
        return default

    if var_type == bool:
        return value.lower() in ("true", "1", "yes", "on")

    return var_type(value)
