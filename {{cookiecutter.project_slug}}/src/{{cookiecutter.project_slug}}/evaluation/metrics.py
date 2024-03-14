"""Metric implementations for model evaluation."""

from typing import List, Union
import numpy as np


def accuracy(y_true: Union[List, np.ndarray], y_pred: Union[List, np.ndarray]) -> float:
    """Calculate accuracy score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy score between 0 and 1.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(y_true == y_pred)


def precision(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    average: str = "macro",
) -> float:
    """Calculate precision score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy ('macro', 'micro', 'weighted').

    Returns:
        Precision score.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))

    precisions = []
    for cls in classes:
        tp = np.sum((y_pred == cls) & (y_true == cls))
        fp = np.sum((y_pred == cls) & (y_true != cls))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        precisions.append(prec)

    return np.mean(precisions)


def recall(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    average: str = "macro",
) -> float:
    """Calculate recall score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy.

    Returns:
        Recall score.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))

    recalls = []
    for cls in classes:
        tp = np.sum((y_pred == cls) & (y_true == cls))
        fn = np.sum((y_pred != cls) & (y_true == cls))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        recalls.append(rec)

    return np.mean(recalls)


def f1_score(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    average: str = "macro",
) -> float:
    """Calculate F1 score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy.

    Returns:
        F1 score.
    """
    prec = precision(y_true, y_pred, average)
    rec = recall(y_true, y_pred, average)

    if prec + rec == 0:
        return 0.0

    return 2 * (prec * rec) / (prec + rec)
