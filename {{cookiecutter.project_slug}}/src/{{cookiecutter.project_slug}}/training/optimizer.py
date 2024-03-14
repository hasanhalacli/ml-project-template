"""Optimizer and scheduler factory functions."""

from typing import Any, Dict, Iterator, Optional

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


def create_optimizer(
    model: nn.Module,
    optimizer_type: str = "adamw",
    learning_rate: float = 1e-3,
    weight_decay: float = 0.01,
    **kwargs: Any,
) -> Optimizer:
    """Create an optimizer for the model.

    Args:
        model: PyTorch model.
        optimizer_type: Type of optimizer ('adam', 'adamw', 'sgd', 'rmsprop').
        learning_rate: Learning rate.
        weight_decay: Weight decay (L2 regularization).
        **kwargs: Additional optimizer arguments.

    Returns:
        Configured optimizer.
    """
    # Separate parameters that should and shouldn't have weight decay
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer_type = optimizer_type.lower()

    if optimizer_type == "adam":
        return torch.optim.Adam(
            optimizer_grouped_parameters,
            lr=learning_rate,
            betas=kwargs.get("betas", (0.9, 0.999)),
            eps=kwargs.get("eps", 1e-8),
        )
    elif optimizer_type == "adamw":
        return torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=learning_rate,
            betas=kwargs.get("betas", (0.9, 0.999)),
            eps=kwargs.get("eps", 1e-8),
        )
    elif optimizer_type == "sgd":
        return torch.optim.SGD(
            optimizer_grouped_parameters,
            lr=learning_rate,
            momentum=kwargs.get("momentum", 0.9),
            nesterov=kwargs.get("nesterov", True),
        )
    elif optimizer_type == "rmsprop":
        return torch.optim.RMSprop(
            optimizer_grouped_parameters,
            lr=learning_rate,
            alpha=kwargs.get("alpha", 0.99),
            eps=kwargs.get("eps", 1e-8),
            momentum=kwargs.get("momentum", 0),
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def create_scheduler(
    optimizer: Optimizer,
    scheduler_type: str = "cosine",
    num_training_steps: Optional[int] = None,
    num_warmup_steps: int = 0,
    **kwargs: Any,
) -> Optional[_LRScheduler]:
    """Create a learning rate scheduler.

    Args:
        optimizer: Optimizer to schedule.
        scheduler_type: Type of scheduler ('cosine', 'linear', 'step', 'plateau').
        num_training_steps: Total number of training steps.
        num_warmup_steps: Number of warmup steps.
        **kwargs: Additional scheduler arguments.

    Returns:
        Configured scheduler or None.
    """
    scheduler_type = scheduler_type.lower()

    if scheduler_type == "none":
        return None

    if scheduler_type == "cosine":
        if num_training_steps is None:
            raise ValueError("num_training_steps required for cosine scheduler")
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps - num_warmup_steps,
            eta_min=kwargs.get("eta_min", 0),
        )

    elif scheduler_type == "linear":
        if num_training_steps is None:
            raise ValueError("num_training_steps required for linear scheduler")

        def lr_lambda(current_step: int) -> float:
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(
                0.0,
                float(num_training_steps - current_step)
                / float(max(1, num_training_steps - num_warmup_steps)),
            )

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    elif scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get("step_size", 10),
            gamma=kwargs.get("gamma", 0.1),
        )

    elif scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get("mode", "min"),
            factor=kwargs.get("factor", 0.1),
            patience=kwargs.get("patience", 10),
            threshold=kwargs.get("threshold", 1e-4),
        )

    elif scheduler_type == "warmup_cosine":
        if num_training_steps is None:
            raise ValueError("num_training_steps required for warmup_cosine scheduler")

        def lr_lambda_warmup(current_step: int) -> float:
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))

            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        import math
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_warmup)

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def get_parameter_count(model: nn.Module) -> Dict[str, int]:
    """Get parameter counts for a model.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with total and trainable parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
{%- else %}


def create_optimizer(**kwargs):
    """Placeholder for non-PyTorch frameworks."""
    raise NotImplementedError("Optimizer factory not implemented for this framework")


def create_scheduler(**kwargs):
    """Placeholder for non-PyTorch frameworks."""
    raise NotImplementedError("Scheduler factory not implemented for this framework")
{%- endif %}
