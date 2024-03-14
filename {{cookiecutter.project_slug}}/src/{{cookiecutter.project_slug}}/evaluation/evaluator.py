"""Model evaluation pipeline."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from loguru import logger

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch
from torch.utils.data import DataLoader

from .metrics import accuracy, precision, recall, f1_score


@dataclass
class EvaluationResult:
    """Container for evaluation results."""

    loss: float
    metrics: Dict[str, float]
    predictions: np.ndarray
    targets: np.ndarray


class Evaluator:
    """Evaluation pipeline for models."""

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: Optional[Callable] = None,
        device: str = "auto",
    ):
        """Initialize evaluator.

        Args:
            model: PyTorch model to evaluate.
            loss_fn: Loss function for evaluation.
            device: Device to run evaluation on.
        """
        from ..utils.reproducibility import get_device

        self.model = model
        self.loss_fn = loss_fn or torch.nn.CrossEntropyLoss()
        self.device = get_device(device)
        self.model.to(self.device)

    def evaluate(
        self,
        dataloader: DataLoader,
        metrics: Optional[List[str]] = None,
    ) -> EvaluationResult:
        """Evaluate model on dataset.

        Args:
            dataloader: DataLoader for evaluation.
            metrics: List of metric names to compute.

        Returns:
            EvaluationResult with loss, metrics, and predictions.
        """
        metrics = metrics or ["accuracy", "precision", "recall", "f1"]

        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in dataloader:
                inputs, targets = self._prepare_batch(batch)
                outputs = self.model(inputs)

                loss = self.loss_fn(outputs, targets)
                total_loss += loss.item()

                preds = outputs.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        avg_loss = total_loss / len(dataloader)
        predictions = np.array(all_preds)
        targets = np.array(all_targets)

        computed_metrics = self._compute_metrics(targets, predictions, metrics)

        logger.info(f"Evaluation - Loss: {avg_loss:.4f}")
        for name, value in computed_metrics.items():
            logger.info(f"  {name}: {value:.4f}")

        return EvaluationResult(
            loss=avg_loss,
            metrics=computed_metrics,
            predictions=predictions,
            targets=targets,
        )

    def _prepare_batch(self, batch: Any) -> tuple:
        """Move batch to device."""
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch
            return inputs.to(self.device), targets.to(self.device)
        elif isinstance(batch, dict):
            return batch["input"].to(self.device), batch["target"].to(self.device)
        raise ValueError(f"Unsupported batch format: {type(batch)}")

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metric_names: List[str],
    ) -> Dict[str, float]:
        """Compute requested metrics."""
        metric_fns = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
        }

        results = {}
        for name in metric_names:
            if name in metric_fns:
                results[name] = metric_fns[name](y_true, y_pred)

        return results
{%- else %}


class Evaluator:
    """Evaluation pipeline placeholder for {{ cookiecutter.ml_framework }}."""

    def __init__(self, model, **kwargs):
        self.model = model

    def evaluate(self, X, y, metrics=None):
        raise NotImplementedError("Implement for {{ cookiecutter.ml_framework }}")
{%- endif %}
