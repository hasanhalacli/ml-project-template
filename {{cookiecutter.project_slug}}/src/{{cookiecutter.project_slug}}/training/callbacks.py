"""Training callbacks for monitoring and control."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from .trainer import Trainer


class Callback(ABC):
    """Base class for training callbacks."""

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Called at the start of training."""
        pass

    def on_train_end(self, trainer: "Trainer") -> None:
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, trainer: "Trainer", epoch: int) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, trainer: "Trainer", epoch: int) -> bool:
        """Called at the end of each epoch.

        Returns:
            True to stop training early, False to continue.
        """
        return False

    def on_batch_begin(self, trainer: "Trainer", batch_idx: int) -> None:
        """Called at the start of each batch."""
        pass

    def on_batch_end(self, trainer: "Trainer", batch_idx: int) -> None:
        """Called at the end of each batch."""
        pass


class CallbackHandler:
    """Manages a collection of callbacks."""

    def __init__(self, callbacks: Optional[List[Callback]] = None):
        """Initialize callback handler.

        Args:
            callbacks: List of callbacks to manage.
        """
        self.callbacks = callbacks or []

    def add_callback(self, callback: Callback) -> None:
        """Add a callback to the handler.

        Args:
            callback: Callback to add.
        """
        self.callbacks.append(callback)

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Dispatch train begin to all callbacks."""
        for callback in self.callbacks:
            callback.on_train_begin(trainer)

    def on_train_end(self, trainer: "Trainer") -> None:
        """Dispatch train end to all callbacks."""
        for callback in self.callbacks:
            callback.on_train_end(trainer)

    def on_epoch_begin(self, trainer: "Trainer", epoch: int) -> None:
        """Dispatch epoch begin to all callbacks."""
        for callback in self.callbacks:
            callback.on_epoch_begin(trainer, epoch)

    def on_epoch_end(self, trainer: "Trainer", epoch: int) -> bool:
        """Dispatch epoch end to all callbacks.

        Returns:
            True if any callback requests early stopping.
        """
        should_stop = False
        for callback in self.callbacks:
            if callback.on_epoch_end(trainer, epoch):
                should_stop = True
        return should_stop

    def on_batch_begin(self, trainer: "Trainer", batch_idx: int) -> None:
        """Dispatch batch begin to all callbacks."""
        for callback in self.callbacks:
            callback.on_batch_begin(trainer, batch_idx)

    def on_batch_end(self, trainer: "Trainer", batch_idx: int) -> None:
        """Dispatch batch end to all callbacks."""
        for callback in self.callbacks:
            callback.on_batch_end(trainer, batch_idx)


class EarlyStoppingCallback(Callback):
    """Stop training when a metric stops improving."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "min",
        metric_key: str = "val_loss",
    ):
        """Initialize early stopping.

        Args:
            patience: Number of epochs without improvement before stopping.
            min_delta: Minimum change to qualify as an improvement.
            mode: 'min' or 'max' - whether lower or higher is better.
            metric_key: Key in trainer's history to monitor.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.metric_key = metric_key

        self.best_value: Optional[float] = None
        self.counter = 0

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Reset state at training start."""
        self.best_value = None
        self.counter = 0

    def on_epoch_end(self, trainer: "Trainer", epoch: int) -> bool:
        """Check if training should stop.

        Returns:
            True if training should stop.
        """
        current = self._get_current_value(trainer)
        if current is None:
            return False

        if self.best_value is None:
            self.best_value = current
            return False

        if self._is_improvement(current):
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            logger.debug(
                f"EarlyStopping: No improvement for {self.counter}/{self.patience} epochs"
            )

        return self.counter >= self.patience

    def _get_current_value(self, trainer: "Trainer") -> Optional[float]:
        """Get current metric value from trainer."""
        return getattr(trainer, "training_state", {}).get(self.metric_key)

    def _is_improvement(self, current: float) -> bool:
        """Check if current value is an improvement."""
        if self.mode == "min":
            return current < self.best_value - self.min_delta
        return current > self.best_value + self.min_delta


class ModelCheckpointCallback(Callback):
    """Save model checkpoints during training."""

    def __init__(
        self,
        checkpoint_dir: str | Path = "checkpoints",
        save_best_only: bool = True,
        save_freq: int = 1,
        metric_key: str = "val_loss",
        mode: str = "min",
    ):
        """Initialize checkpoint callback.

        Args:
            checkpoint_dir: Directory to save checkpoints.
            save_best_only: Only save when metric improves.
            save_freq: Save frequency in epochs (if not save_best_only).
            metric_key: Metric to monitor for best model.
            mode: 'min' or 'max' for metric comparison.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.metric_key = metric_key
        self.mode = mode

        self.best_value: Optional[float] = None

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Create checkpoint directory."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_value = None

    def on_epoch_end(self, trainer: "Trainer", epoch: int) -> bool:
        """Save checkpoint if conditions are met."""
        current = trainer.training_state.get(self.metric_key)

        if self.save_best_only:
            if current is None:
                return False

            if self.best_value is None or self._is_better(current):
                self.best_value = current
                path = self.checkpoint_dir / "best_model.pt"
                trainer.save_checkpoint(path, metric_value=current)
        else:
            if (epoch + 1) % self.save_freq == 0:
                path = self.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
                trainer.save_checkpoint(path)

        return False

    def _is_better(self, current: float) -> bool:
        """Check if current value is better than best."""
        if self.mode == "min":
            return current < self.best_value
        return current > self.best_value


class LoggingCallback(Callback):
    """Log training metrics to console and file."""

    def __init__(
        self,
        log_interval: int = 100,
        log_to_file: bool = False,
        log_dir: Optional[str | Path] = None,
    ):
        """Initialize logging callback.

        Args:
            log_interval: Log every N batches.
            log_to_file: Whether to log to file.
            log_dir: Directory for log files.
        """
        self.log_interval = log_interval
        self.log_to_file = log_to_file
        self.log_dir = Path(log_dir) if log_dir else None

        self.epoch_losses: List[float] = []

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Log training start."""
        logger.info("=" * 50)
        logger.info("Training Started")
        logger.info(f"Epochs: {trainer.config.epochs}")
        logger.info(f"Device: {trainer.device}")
        logger.info("=" * 50)

    def on_epoch_begin(self, trainer: "Trainer", epoch: int) -> None:
        """Reset epoch metrics."""
        self.epoch_losses = []

    def on_batch_end(self, trainer: "Trainer", batch_idx: int) -> None:
        """Log batch metrics at intervals."""
        if (batch_idx + 1) % self.log_interval == 0:
            logger.debug(
                f"Epoch {trainer.current_epoch + 1} - "
                f"Batch {batch_idx + 1} - "
                f"Step {trainer.global_step}"
            )

    def on_train_end(self, trainer: "Trainer") -> None:
        """Log training completion."""
        logger.info("=" * 50)
        logger.info("Training Completed")
        logger.info(f"Total steps: {trainer.global_step}")
        logger.info(f"Best metric: {trainer.best_metric:.4f}")
        logger.info("=" * 50)


class TensorBoardCallback(Callback):
    """Log metrics to TensorBoard."""

    def __init__(self, log_dir: str | Path = "runs"):
        """Initialize TensorBoard callback.

        Args:
            log_dir: Directory for TensorBoard logs.
        """
        self.log_dir = Path(log_dir)
        self.writer = None

    def on_train_begin(self, trainer: "Trainer") -> None:
        """Initialize TensorBoard writer."""
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
            logger.info(f"TensorBoard logging to {self.log_dir}")
        except ImportError:
            logger.warning("TensorBoard not installed. Skipping TensorBoard logging.")

    def on_epoch_end(self, trainer: "Trainer", epoch: int) -> bool:
        """Log epoch metrics to TensorBoard."""
        if self.writer is None:
            return False

        state = trainer.training_state
        for key, value in state.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, epoch)

        return False

    def on_train_end(self, trainer: "Trainer") -> None:
        """Close TensorBoard writer."""
        if self.writer:
            self.writer.close()
