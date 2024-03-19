#!/usr/bin/env python3
"""Training script."""

import argparse
from pathlib import Path

from loguru import logger

from src.{{ cookiecutter.project_slug }}.utils import Config, set_seed, setup_logging
from src.{{ cookiecutter.project_slug }}.models import ModelRegistry
from src.{{ cookiecutter.project_slug }}.training import (
    Trainer,
    TrainerConfig,
    create_optimizer,
    create_scheduler,
    EarlyStoppingCallback,
    ModelCheckpointCallback,
    LoggingCallback,
)


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Config file path"
    )
    parser.add_argument("--model", type=str, default="mlp", help="Model name")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)

    # Apply overrides
    if args.epochs:
        config.training.epochs = args.epochs
    if args.lr:
        config.training.learning_rate = args.lr
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.seed:
        config.seed = args.seed

    # Setup
    set_seed(config.seed)
    setup_logging(log_dir=args.output_dir)

    logger.info(f"Configuration: {config.to_dict()}")

    # Create model
    model = ModelRegistry.create(
        args.model,
        input_size=config.model.hidden_size,
        hidden_size=config.model.hidden_size,
        output_size=10,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    )
    logger.info(f"Model:\n{model.summary()}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    # Create callbacks
    callbacks = [
        LoggingCallback(log_interval=config.training.log_interval),
        ModelCheckpointCallback(
            checkpoint_dir=Path(args.output_dir) / "checkpoints",
            save_best_only=True,
        ),
        EarlyStoppingCallback(
            patience=config.training.early_stopping_patience,
        ),
    ]

    # Create trainer config
    trainer_config = TrainerConfig(
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        gradient_clip=config.training.gradient_clip,
        accumulation_steps=config.training.accumulation_steps,
        use_amp=config.training.use_amp,
        device=config.device,
    )

    # Note: In a real project, you would load your actual dataset here
    # This is a placeholder that shows the structure
    logger.info("Note: Replace with actual data loading")
    logger.info(f"Would load data from: {config.data.train_path}")

    # Example: Create dummy data for demonstration
    # train_loader, val_loader = create_dataloaders(dataset, ...)

    # trainer = Trainer(
    #     model=model,
    #     optimizer=optimizer,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     config=trainer_config,
    #     callbacks=callbacks,
    # )

    # history = trainer.train()

    logger.info("Training script setup complete")
    logger.info(f"Outputs would be saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
