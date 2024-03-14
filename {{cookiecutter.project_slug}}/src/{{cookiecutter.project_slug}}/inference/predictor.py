"""Inference wrapper for model predictions."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch


class Predictor:
    """Wrapper for model inference."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "auto",
        preprocess_fn: Optional[callable] = None,
        postprocess_fn: Optional[callable] = None,
    ):
        """Initialize predictor.

        Args:
            model: Trained PyTorch model.
            device: Device for inference.
            preprocess_fn: Optional preprocessing function.
            postprocess_fn: Optional postprocessing function.
        """
        from ..utils.reproducibility import get_device

        self.device = get_device(device)
        self.model = model.to(self.device)
        self.model.eval()

        self.preprocess_fn = preprocess_fn
        self.postprocess_fn = postprocess_fn

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        model_class: type,
        model_kwargs: Dict[str, Any],
        device: str = "auto",
        **kwargs,
    ) -> "Predictor":
        """Load predictor from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            model_class: Model class to instantiate.
            model_kwargs: Arguments for model constructor.
            device: Device for inference.
            **kwargs: Additional predictor arguments.

        Returns:
            Predictor instance.
        """
        model = model_class(**model_kwargs)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        return cls(model, device=device, **kwargs)

    def predict(
        self,
        inputs: Union[np.ndarray, torch.Tensor, List],
        return_probabilities: bool = False,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Make predictions on inputs.

        Args:
            inputs: Input data.
            return_probabilities: Whether to return probabilities.

        Returns:
            Predictions as numpy array or dict with predictions and probabilities.
        """
        # Preprocess
        if self.preprocess_fn:
            inputs = self.preprocess_fn(inputs)

        # Convert to tensor
        if isinstance(inputs, np.ndarray):
            inputs = torch.tensor(inputs, dtype=torch.float32)
        elif isinstance(inputs, list):
            inputs = torch.tensor(inputs, dtype=torch.float32)

        inputs = inputs.to(self.device)

        # Add batch dimension if needed
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(0)

        # Inference
        with torch.no_grad():
            outputs = self.model(inputs)

            if return_probabilities:
                probabilities = torch.softmax(outputs, dim=-1)
                predictions = outputs.argmax(dim=-1)

                result = {
                    "predictions": predictions.cpu().numpy(),
                    "probabilities": probabilities.cpu().numpy(),
                }
            else:
                predictions = outputs.argmax(dim=-1)
                result = predictions.cpu().numpy()

        # Postprocess
        if self.postprocess_fn:
            result = self.postprocess_fn(result)

        return result

    def predict_batch(
        self,
        inputs: Union[np.ndarray, torch.Tensor],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Make predictions in batches.

        Args:
            inputs: Input data array.
            batch_size: Batch size for processing.

        Returns:
            All predictions as numpy array.
        """
        if isinstance(inputs, np.ndarray):
            inputs = torch.tensor(inputs, dtype=torch.float32)

        all_preds = []

        for i in range(0, len(inputs), batch_size):
            batch = inputs[i : i + batch_size].to(self.device)

            with torch.no_grad():
                outputs = self.model(batch)
                preds = outputs.argmax(dim=-1)
                all_preds.append(preds.cpu())

        return torch.cat(all_preds).numpy()
{%- else %}


class Predictor:
    """Inference wrapper placeholder for {{ cookiecutter.ml_framework }}."""

    def __init__(self, model, **kwargs):
        self.model = model

    def predict(self, inputs):
        raise NotImplementedError("Implement for {{ cookiecutter.ml_framework }}")
{%- endif %}
