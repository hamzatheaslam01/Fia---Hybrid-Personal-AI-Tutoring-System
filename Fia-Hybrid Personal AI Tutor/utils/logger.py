"""
FIA Logger - Structured logging with file + console output.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

import config


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a structured logger with console + file handlers."""
    logger = logging.getLogger(f"fia.{name}")

    if logger.handlers:
        return logger  # Already configured

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)-20s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler (daily log files)
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = config.LOG_DIR / f"fia_{today}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
