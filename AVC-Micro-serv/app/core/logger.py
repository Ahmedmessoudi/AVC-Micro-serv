"""
AVC / Stroke Prediction Microservice V3.0
==========================================
Logging module using Loguru.

Why Loguru?
- Simpler API than stdlib logging
- Structured output (JSON-ready for log aggregation)
- Automatic rotation and retention
- Beautiful colored console output
- Thread-safe by default
"""

import sys
from loguru import logger
from app.core.config import settings


def setup_logger():
    """
    Configure the application logger.

    Sets up:
    - Console output with color formatting
    - File output with rotation (10 MB max, 7 days retention)
    - Log level from settings
    """
    # Remove default Loguru handler
    logger.remove()

    # Console handler — colorized, human-readable
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        level=settings.log_level.upper(),
        colorize=True,
    )

    # File handler — structured, rotated
    logger.add(
        "logs/avc_service_{time:YYYY-MM-DD}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        encoding="utf-8",
    )

    logger.info(f"Logger initialized — level={settings.log_level}")
    return logger


# Initialize logger on import
setup_logger()
