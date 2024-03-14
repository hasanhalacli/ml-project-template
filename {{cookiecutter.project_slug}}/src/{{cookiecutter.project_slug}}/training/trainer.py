"""Main training loop implementation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from loguru import logger
from tqdm import tqdm

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from ..utils.reproducibility import get_device


@dataclass
class TrainerConfig:
    """Configuration for the Trainer."""

    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    use_amp: bool = True
    log_interval: int = 100
    eval_interval: int = 1
    checkpoint_dir: str = "checkpoints"
    device: str = "auto"


class Trainer:
    """Training loop manager with callbacks and mixed precision support."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[TrainerConfig] = None,
        scheduler: Optional[Any] = None,
        callbacks: Optional[List["Callback"]] = None,
        loss_fn: Optional[Callable] = None,
    ):
        """Initialize the Trainer.

        Args:
            model: PyTorch model to train.
            optimizer: Optimizer for training.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            config: Trainer configuration.
            scheduler: Learning rate scheduler.
            callbacks: List of callbacks.
            loss_fn: Loss function (defaults to CrossEntropyLoss).
        """
        self.config = config or TrainerConfig()
        self.device = get_device(self.config.device)

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.callbacks = callbacks or []
        self.callback_handler = CallbackHandler(self.callbacks)

        self.scaler = GradScaler() if self.config.use_amp else None

        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = float("inf")
        self.training_state: Dict[str, Any] = {}

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dictionary with training history.
        """
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Training for {self.config.epochs} epochs")

        history = {"train_loss": [], "val_loss": [], "val_metrics": []}

        self.callback_handler.on_train_begin(self)

        for epoch in range(self.config.epochs):
            self.current_epoch = epoch

            self.callback_handler.on_epoch_begin(self, epoch)

            train_loss = self._train_epoch()
            history["train_loss"].append(train_loss)

            if self.val_loader and (epoch + 1) % self.config.eval_interval == 0:
                val_loss, val_metrics = self._validate()
                history["val_loss"].append(val_loss)
                history["val_metrics"].append(val_metrics)

                logger.info(
                    f"Epoch {epoch + 1}/{self.config.epochs} - "
                    f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}"
                )
            else:
                logger.info(
                    f"Epoch {epoch + 1}/{self.config.epochs} - "
                    f"Train Loss: {train_loss:.4f}"
                )

            should_stop = self.callback_handler.on_epoch_end(self, epoch)
            if should_stop:
                logger.info("Early stopping triggered")
                break

        self.callback_handler.on_train_end(self)

        return history

    def _train_epoch(self) -> float:
        """Run one training epoch.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}",
            leave=False,
        )

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(progress_bar):
            self.callback_handler.on_batch_begin(self, batch_idx)

            loss = self._train_step(batch, batch_idx)
            total_loss += loss
            num_batches += 1

            progress_bar.set_postfix({"loss": f"{loss:.4f}"})

            self.callback_handler.on_batch_end(self, batch_idx)
            self.global_step += 1

        return total_loss / num_batches

    def _train_step(self, batch: Any, batch_idx: int) -> float:
        """Execute single training step.

        Args:
            batch: Batch of training data.
            batch_idx: Index of current batch.

        Returns:
            Loss value for this batch.
        """
        inputs, targets = self._prepare_batch(batch)

        if self.config.use_amp:
            with autocast():
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss = loss / self.config.accumulation_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.config.accumulation_steps == 0:
                if self.config.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                if self.scheduler:
                    self.scheduler.step()
        else:
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            loss = loss / self.config.accumulation_steps
            loss.backward()

            if (batch_idx + 1) % self.config.accumulation_steps == 0:
                if self.config.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()

                if self.scheduler:
                    self.scheduler.step()

        return loss.item() * self.config.accumulation_steps

    def _validate(self) -> tuple[float, Dict[str, float]]:
        """Run validation loop.

        Returns:
            Tuple of (validation loss, metrics dictionary).
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation", leave=False):
                inputs, targets = self._prepare_batch(batch)

                if self.config.use_amp:
                    with autocast():
                        outputs = self.model(inputs)
                        loss = self.loss_fn(outputs, targets)
                else:
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)

                total_loss += loss.item()
                num_batches += 1

                preds = outputs.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        avg_loss = total_loss / num_batches
        accuracy = sum(p == t for p, t in zip(all_preds, all_targets)) / len(all_preds)

        metrics = {"accuracy": accuracy}

        return avg_loss, metrics

    def _prepare_batch(self, batch: Any) -> tuple:
        """Move batch data to device.

        Args:
            batch: Batch from dataloader.

        Returns:
            Tuple of (inputs, targets) on device.
        """
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            inputs, targets = batch
            return inputs.to(self.device), targets.to(self.device)
        elif isinstance(batch, dict):
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)
            return inputs, targets
        else:
            raise ValueError(f"Unsupported batch format: {type(batch)}")

    def save_checkpoint(self, path: str | Path, **extra_data: Any) -> None:
        """Save training checkpoint.

        Args:
            path: Path to save checkpoint.
            **extra_data: Additional data to save.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            **extra_data,
        }

        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if self.scaler:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str | Path) -> Dict[str, Any]:
        """Load training checkpoint.

        Args:
            path: Path to checkpoint file.

        Returns:
            Additional data stored in checkpoint.
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_metric = checkpoint.get("best_metric", float("inf"))

        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if self.scaler and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        logger.info(f"Loaded checkpoint from {path}")

        return {
            k: v for k, v in checkpoint.items()
            if k not in {
                "model_state_dict", "optimizer_state_dict",
                "scheduler_state_dict", "scaler_state_dict",
                "epoch", "global_step", "best_metric"
            }
        }


# Import callback classes for type hints
from .callbacks import Callback, CallbackHandler
{%- else %}
# Placeholder for non-PyTorch implementations
class Trainer:
    """Training manager placeholder for {{ cookiecutter.ml_framework }}."""

    def __init__(self, **kwargs):
        raise NotImplementedError(
            "Trainer for {{ cookiecutter.ml_framework }} not fully implemented. "
            "Please use framework-specific training utilities."
        )
{%- endif %}
