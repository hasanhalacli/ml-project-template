"""Dataset classes for data loading."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

{%- if cookiecutter.ml_framework == "pytorch" %}
import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    """Abstract base class for PyTorch datasets."""

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        """Initialize dataset.

        Args:
            data_path: Path to data directory or file.
            transform: Transform to apply to features.
            target_transform: Transform to apply to targets.
        """
        self.data_path = Path(data_path) if data_path else None
        self.transform = transform
        self.target_transform = target_transform

        self.data: List[Any] = []
        self.targets: List[Any] = []

    @abstractmethod
    def __len__(self) -> int:
        """Return dataset length."""
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        """Get item by index."""
        pass

    def apply_transforms(
        self, data: Any, target: Any
    ) -> Tuple[Any, Any]:
        """Apply transforms to data and target.

        Args:
            data: Input data.
            target: Target label.

        Returns:
            Transformed (data, target) tuple.
        """
        if self.transform:
            data = self.transform(data)
        if self.target_transform:
            target = self.target_transform(target)
        return data, target


class CSVDataset(BaseDataset):
    """Dataset for loading data from CSV files."""

    def __init__(
        self,
        csv_path: Union[str, Path],
        feature_columns: Optional[List[str]] = None,
        target_column: str = "target",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        """Initialize CSV dataset.

        Args:
            csv_path: Path to CSV file.
            feature_columns: List of feature column names. If None, uses all except target.
            target_column: Name of target column.
            transform: Transform to apply to features.
            target_transform: Transform to apply to targets.
        """
        super().__init__(csv_path, transform, target_transform)

        self.df = pd.read_csv(csv_path)
        self.target_column = target_column

        if feature_columns:
            self.feature_columns = feature_columns
        else:
            self.feature_columns = [
                c for c in self.df.columns if c != target_column
            ]

        self.data = self.df[self.feature_columns].values.astype(np.float32)
        self.targets = self.df[target_column].values

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get sample by index.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (features, target) tensors.
        """
        features = torch.tensor(self.data[idx], dtype=torch.float32)
        target = torch.tensor(self.targets[idx], dtype=torch.long)

        return self.apply_transforms(features, target)


class InMemoryDataset(BaseDataset):
    """Dataset for in-memory numpy arrays."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        """Initialize in-memory dataset.

        Args:
            features: Feature array of shape (n_samples, n_features).
            targets: Target array of shape (n_samples,).
            transform: Transform to apply to features.
            target_transform: Transform to apply to targets.
        """
        super().__init__(None, transform, target_transform)

        self.data = features.astype(np.float32)
        self.targets = targets

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get sample by index.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (features, target) tensors.
        """
        features = torch.tensor(self.data[idx], dtype=torch.float32)
        target = torch.tensor(self.targets[idx], dtype=torch.long)

        return self.apply_transforms(features, target)


class FolderDataset(BaseDataset):
    """Dataset for loading files from directory structure.

    Expected structure:
        data_path/
            class_0/
                file1.ext
                file2.ext
            class_1/
                file3.ext
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        extensions: Tuple[str, ...] = (".npy",),
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        """Initialize folder dataset.

        Args:
            data_path: Root directory containing class folders.
            extensions: File extensions to include.
            transform: Transform to apply to features.
            target_transform: Transform to apply to targets.
        """
        super().__init__(data_path, transform, target_transform)

        self.extensions = extensions
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_idx: Dict[str, int] = {}

        self._find_classes()
        self._find_samples()

    def _find_classes(self) -> None:
        """Find class folders and create mapping."""
        classes = sorted([
            d.name for d in self.data_path.iterdir()
            if d.is_dir()
        ])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

    def _find_samples(self) -> None:
        """Find all samples in class folders."""
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.data_path / class_name
            for file_path in class_dir.iterdir():
                if file_path.suffix.lower() in self.extensions:
                    self.samples.append((file_path, class_idx))

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get sample by index.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (features, target) tensors.
        """
        file_path, target = self.samples[idx]

        # Load data based on extension
        if file_path.suffix == ".npy":
            data = np.load(file_path).astype(np.float32)
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        features = torch.tensor(data, dtype=torch.float32)
        target = torch.tensor(target, dtype=torch.long)

        return self.apply_transforms(features, target)
{%- else %}


class BaseDataset(ABC):
    """Abstract base class for datasets."""

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None,
    ):
        """Initialize dataset.

        Args:
            data_path: Path to data.
            transform: Transform to apply.
        """
        self.data_path = Path(data_path) if data_path else None
        self.transform = transform
        self.data = None
        self.targets = None

    @abstractmethod
    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load data and targets."""
        pass


class CSVDataset(BaseDataset):
    """Dataset for CSV files."""

    def __init__(
        self,
        csv_path: Union[str, Path],
        target_column: str = "target",
        feature_columns: Optional[List[str]] = None,
    ):
        super().__init__(csv_path)
        self.target_column = target_column
        self.feature_columns = feature_columns

    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load data from CSV."""
        df = pd.read_csv(self.data_path)

        if self.feature_columns:
            X = df[self.feature_columns].values
        else:
            X = df.drop(columns=[self.target_column]).values

        y = df[self.target_column].values

        return X, y
{%- endif %}
