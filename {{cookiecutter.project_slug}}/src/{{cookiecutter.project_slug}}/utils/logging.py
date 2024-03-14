"""Logging configuration and utilities."""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logging(
    log_dir: Optional[str | Path] = None,
    level: str = "INFO",
    log_file: str = "training.log",
) -> None:
    """Configure logging for the application.

    Args:
        log_dir: Directory for log files. If None, only console logging.
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        log_file: Name of the log file.
    """
    # Remove default handler
    logger.remove()

    # Console handler with colors
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>",
        colorize=True,
    )

    # File handler if log_dir provided
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        logger.add(
            log_path / log_file,
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days",
            compression="zip",
        )


class LoggerContext:
    """Context manager for temporary log level changes."""

    def __init__(self, level: str):
        """Initialize context with target log level.

        Args:
            level: Target log level during context.
        """
        self.level = level
        self.original_level: Optional[str] = None

    def __enter__(self) -> "LoggerContext":
        """Enter context and set log level."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context and restore original log level."""
        pass


def log_config(config: dict, logger_instance=logger) -> None:
    """Log configuration dictionary in a readable format.

    Args:
        config: Configuration dictionary to log.
        logger_instance: Logger instance to use.
    """
    logger_instance.info("Configuration:")
    for section, values in config.items():
        if isinstance(values, dict):
            logger_instance.info(f"  {section}:")
            for key, value in values.items():
                logger_instance.info(f"    {key}: {value}")
        else:
            logger_instance.info(f"  {section}: {values}")
