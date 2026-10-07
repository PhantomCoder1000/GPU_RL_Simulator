"""Package-local, UTC logging. No root logger or import-time setup."""

import logging
from pathlib import Path
import time

LOGGER_NAME = "gpu_robot_platform"


def configure_logging(
    *, level: str | int = "INFO", file_path: str | Path | None = None
) -> logging.Logger:
    # Validate and construct replacements before changing existing handlers.
    if isinstance(level, str):
        resolved = logging.getLevelNamesMapping().get(level.upper())
    else:
        resolved = level if type(level) is int and level >= 0 else None
    if resolved is None:
        raise ValueError(f"invalid logging level: {level!r}")
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    handlers = [logging.StreamHandler()]
    if file_path is not None:
        # The caller explicitly supplies an existing output directory.
        handlers.append(logging.FileHandler(file_path, encoding="utf-8"))
    logger = logging.getLogger(LOGGER_NAME)
    for old in tuple(logger.handlers):
        if getattr(old, "_gpu_robot_managed", False):
            logger.removeHandler(old)
            old.close()
    logger.setLevel(resolved)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        handler._gpu_robot_managed = True
        logger.addHandler(handler)
    return logger
