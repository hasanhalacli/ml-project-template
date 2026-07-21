# ML Project Template

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Cookiecutter](https://img.shields.io/badge/built%20with-Cookiecutter-ff69b4.svg)](https://github.com/cookiecutter/cookiecutter)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![uv](https://img.shields.io/badge/uv-package%20manager-blueviolet)](https://github.com/astral-sh/uv)

A production-ready Cookiecutter template for machine learning projects. Batteries included: training pipelines, model serving, testing, CI/CD, and Docker support.

## Features

- **Modular Architecture**: Clean separation of data, models, training, and inference
- **Multiple ML Frameworks**: PyTorch, TensorFlow, or scikit-learn
- **Training Pipeline**: Callbacks, checkpointing, early stopping, logging
- **Model Serving**: Optional FastAPI server with health checks and metrics
- **Testing**: pytest setup with fixtures and coverage reporting
- **CI/CD**: GitHub Actions for testing, linting, and Docker builds
- **Docker**: Multi-stage Dockerfile for efficient container builds
- **Reproducibility**: Seed management and configuration versioning
- **Modern Tooling**: uv, ruff, black, mypy, pre-commit

## Quick Start

### Requirements

- Python 3.10+
- [Cookiecutter](https://cookiecutter.readthedocs.io/) or [uv](https://github.com/astral-sh/uv)

### Generate Project

```bash
# Using cookiecutter
cookiecutter gh:hasanhalacli/ml-project-template

# Or using uv
uvx cookiecutter gh:hasanhalacli/ml-project-template
```

### Interactive Prompts

```
project_name [My ML Project]: Sentiment Classifier
project_slug [sentiment_classifier]:
project_description [A machine learning project]: BERT-based sentiment classification
author_name [Your Name]: Hasan Halacli
author_email [your.email@example.com]: hasan@halacli.com
python_version [3.10]:
use_docker [yes]:
use_github_actions [yes]:
ml_framework [pytorch]:
include_fastapi [yes]:
license [MIT]:
```

### Project Setup

```bash
cd sentiment_classifier

# Install with uv
uv sync

# Or with pip
pip install -e ".[dev]"

# Run tests
pytest

# Start training
python scripts/train.py --config configs/config.yaml

# Serve model (if FastAPI enabled)
python scripts/serve.py
```

## Generated Project Structure

```
sentiment_classifier/
├── src/
│   └── sentiment_classifier/
│       ├── data/
│       │   ├── dataset.py      # Dataset classes
│       │   ├── transforms.py   # Data transformations
│       │   └── loader.py       # DataLoader factory
│       ├── models/
│       │   ├── base.py         # Abstract base model
│       │   ├── registry.py     # Model registry
│       │   └── layers/         # Custom layers
│       ├── training/
│       │   ├── trainer.py      # Training loop
│       │   ├── callbacks.py    # Training callbacks
│       │   └── optimizer.py    # Optimizer factory
│       ├── evaluation/
│       │   ├── metrics.py      # Metric implementations
│       │   └── evaluator.py    # Evaluation pipeline
│       ├── inference/
│       │   ├── predictor.py    # Inference wrapper
│       │   └── server.py       # FastAPI server
│       └── utils/
│           ├── config.py       # Config management
│           ├── logging.py      # Logging setup
│           └── reproducibility.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── serve.py
├── tests/
├── configs/
│   ├── config.yaml
│   └── logging.yaml
├── notebooks/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── Makefile
└── .github/workflows/
```

## Template Features

### Training Pipeline

The trainer supports:
- Gradient accumulation
- Mixed precision training (AMP)
- Gradient clipping
- Learning rate scheduling
- Early stopping
- Model checkpointing
- TensorBoard/W&B logging

### Callbacks

Built-in callbacks:
- `EarlyStoppingCallback` - Stop on metric plateau
- `ModelCheckpointCallback` - Save best/periodic checkpoints
- `LoggingCallback` - Console and file logging
- `TensorBoardCallback` - TensorBoard integration

### Model Registry

Register and retrieve models by name:

```python
from src.models.registry import ModelRegistry

@ModelRegistry.register("bert_classifier")
class BertClassifier(BaseModel):
    ...

model = ModelRegistry.create("bert_classifier", num_classes=3)
```

### FastAPI Server

Production-ready endpoints:
- `POST /predict` - Single prediction
- `POST /predict/batch` - Batch predictions
- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics

## Development

### Testing Template

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run template tests
pytest tests/

# Test template generation
python tests/test_template.py
```

### Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

## License

MIT License - see [LICENSE](LICENSE)

## Author

**Hasan Halacli** — AI Solution Architect & Technical Lead

[Portfolio](https://www.halacli.com/) · [Blog](https://www.halacli.com/blog.html) · [LinkedIn](https://www.linkedin.com/in/hasan-h-326b5a171/) · [GitHub](https://github.com/hasanhalacli)
