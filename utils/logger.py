"""
Centralized Logging Configuration for NMPC Project

This module provides a unified logging interface across all project modules.
Replaces scattered print() statements with structured logging.

Usage:
    from utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Message")
    logger.debug("Detailed info")
    logger.warning("Warning")
    logger.error("Error occurred")

References:
    - Paper Section 3.7: Computational Implementation
    - Follows Python logging best practices (PEP 282)
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


# Color codes for terminal output
class LogColors:
    """ANSI color codes for terminal logging."""
    RESET = '\033[0m'
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'


class ColoredFormatter(logging.Formatter):
    """Custom formatter with color support for console output."""

    FORMATS = {
        logging.DEBUG: LogColors.CYAN + '%(levelname)-8s' + LogColors.RESET + ' %(message)s',
        logging.INFO: LogColors.GREEN + '%(levelname)-8s' + LogColors.RESET + ' %(message)s',
        logging.WARNING: LogColors.YELLOW + '%(levelname)-8s' + LogColors.RESET + ' %(message)s',
        logging.ERROR: LogColors.RED + '%(levelname)-8s' + LogColors.RESET + ' %(message)s',
        logging.CRITICAL: LogColors.BOLD + LogColors.RED + '%(levelname)-8s' + LogColors.RESET + ' %(message)s',
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno, '%(levelname)-8s %(message)s')
        formatter = logging.Formatter(log_fmt, datefmt='%H:%M:%S')
        return formatter.format(record)


class FileFormatter(logging.Formatter):
    """File formatter with timestamp and module information."""

    def __init__(self):
        super().__init__(
            fmt='%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )


def setup_logging(level=logging.INFO, log_file=None, console=True):
    """
    Configure logging for the entire application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, no file logging.
        console: Whether to log to console (default: True)

    Returns:
        Root logger configured with handlers
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()

    # Console handler (colored)
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(ColoredFormatter())
        root_logger.addHandler(console_handler)

    # File handler (detailed)
    if log_file:
        # Create logs directory if needed
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)  # Always log everything to file
        file_handler.setFormatter(FileFormatter())
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name):
    """
    Get a logger instance for a module.

    Args:
        name: Module name (typically __name__)

    Returns:
        Logger instance

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Controller initialized")
    """
    return logging.getLogger(name)


def log_section_header(logger, title, width=70, char='='):
    """
    Log a formatted section header.

    Args:
        logger: Logger instance
        title: Section title
        width: Total width of header (default: 70)
        char: Character to use for border (default: '=')

    Example:
        >>> log_section_header(logger, "NMPC SIMULATION")
        ======================================================================
          NMPC SIMULATION
        ======================================================================
    """
    logger.info(char * width)
    logger.info(f"  {title}")
    logger.info(char * width)


def log_subsection(logger, title, width=70, char='-'):
    """
    Log a formatted subsection header.

    Args:
        logger: Logger instance
        title: Subsection title
        width: Total width of header (default: 70)
        char: Character to use for border (default: '-')
    """
    logger.info(char * width)
    logger.info(title)
    logger.info(char * width)


def log_config(logger, config_dict, title="Configuration"):
    """
    Log configuration parameters in a formatted way.

    Args:
        logger: Logger instance
        config_dict: Dictionary of configuration parameters
        title: Title for the configuration block

    Example:
        >>> log_config(logger, {'N': 10, 'dT': 0.1}, "NMPC Parameters")
        Configuration: NMPC Parameters
          N  : 10
          dT : 0.1
    """
    logger.info(f"{title}:")
    for key, value in config_dict.items():
        logger.info(f"  {key:20s}: {value}")


def log_metrics(logger, metrics_dict, title="Metrics"):
    """
    Log performance metrics in a formatted way.

    Args:
        logger: Logger instance
        metrics_dict: Dictionary of metrics
        title: Title for the metrics block

    Example:
        >>> log_metrics(logger, {
        ...     'Lateral RMSE': '0.342m',
        ...     'Solver time': '42.15ms'
        ... })
    """
    logger.info(f"\n{title}:")
    for metric, value in metrics_dict.items():
        logger.info(f"  {metric:20s}: {value}")


def log_progress(logger, current, total, prefix='Progress'):
    """
    Log progress for long-running operations.

    Args:
        logger: Logger instance
        current: Current iteration/step
        total: Total iterations/steps
        prefix: Prefix for the progress message

    Example:
        >>> log_progress(logger, 45, 100, 'Simulation')
        Simulation: [45/100] (45%)
    """
    percentage = (current / total) * 100 if total > 0 else 0
    logger.info(f"{prefix}: [{current}/{total}] ({percentage:.1f}%)")


# Default configuration - can be overridden by main script
DEFAULT_LOG_LEVEL = logging.INFO
DEFAULT_LOG_FILE = None  # Set by main scripts if needed
