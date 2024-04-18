.PHONY: install install-dev test lint format clean train serve

# Installation
install:
	uv sync

install-dev:
	uv sync --all-extras

# Testing
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-fast:
	pytest tests/ -v -x

# Linting and formatting
lint:
	ruff check src/ scripts/ tests/
	mypy src/

format:
	black src/ scripts/ tests/
	isort src/ scripts/ tests/
	ruff check --fix src/ scripts/ tests/

# Training
train:
	python scripts/train.py --config configs/config.yaml

{%- if cookiecutter.include_fastapi == "yes" %}
# Serving
serve:
	uvicorn src.{{ cookiecutter.project_slug }}.inference.server:app --reload --host 0.0.0.0 --port 8000
{%- endif %}

# Cleanup
clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf *.egg-info dist build
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Docker
{%- if cookiecutter.use_docker == "yes" %}
docker-build:
	docker build -t {{ cookiecutter.project_slug }}:latest .

docker-run:
	docker run -p 8000:8000 {{ cookiecutter.project_slug }}:latest
{%- endif %}

# Help
help:
	@echo "Available commands:"
	@echo "  install      - Install dependencies"
	@echo "  install-dev  - Install with dev dependencies"
	@echo "  test         - Run tests with coverage"
	@echo "  lint         - Run linters"
	@echo "  format       - Format code"
	@echo "  train        - Run training"
{%- if cookiecutter.include_fastapi == "yes" %}
	@echo "  serve        - Start API server"
{%- endif %}
	@echo "  clean        - Clean build artifacts"
