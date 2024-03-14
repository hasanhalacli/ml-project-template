"""DataLoader factory and utilities."""

from typing import Any, Dict, Optional, Tuple

{%- if cookiecutter.ml_framework == "pytorch" %}
from torch.utils.data import DataLoader, Dataset, random_split


def create_dataloaders(
    dataset: Dataset,
    batch_size: int = 32,
    val_split: float = 0.2,
    test_split: float = 0.1,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle_train: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders.

    Args:
        dataset: Full dataset to split.
        batch_size: Batch size for dataloaders.
        val_split: Fraction for validation set.
        test_split: Fraction for test set.
        num_workers: Number of data loading workers.
        pin_memory: Pin memory for GPU transfer.
        shuffle_train: Shuffle training data.
        seed: Random seed for splitting.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    import torch

    # Calculate split sizes
    total_size = len(dataset)
    test_size = int(total_size * test_split)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size - test_size

    # Split dataset
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


def create_single_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """Create a single dataloader.

    Args:
        dataset: Dataset to load.
        batch_size: Batch size.
        shuffle: Whether to shuffle data.
        num_workers: Number of workers.
        pin_memory: Pin memory for GPU.
        drop_last: Drop last incomplete batch.

    Returns:
        Configured DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
{%- else %}
from sklearn.model_selection import train_test_split
import numpy as np


def create_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    val_split: float = 0.2,
    test_split: float = 0.1,
    seed: int = 42,
) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
    """Split data into train, validation, and test sets.

    Args:
        X: Feature array.
        y: Target array.
        val_split: Validation fraction.
        test_split: Test fraction.
        seed: Random seed.

    Returns:
        Tuple of ((X_train, y_train), (X_val, y_val), (X_test, y_test)).
    """
    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_split, random_state=seed
    )

    # Then split train/val from remaining
    val_size_adjusted = val_split / (1 - test_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=seed
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
{%- endif %}
