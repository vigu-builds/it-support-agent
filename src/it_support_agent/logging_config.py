"""Central logging setup: console + rotating file in ``logs/agent.log``."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from .config import Settings

_CONFIGURED = False


def setup_logging(settings: Settings) -> None:
    """Configure the root ``it_support_agent`` logger once per process."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    logger = logging.getLogger("it_support_agent")
    logger.setLevel(settings.log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.log_dir / "agent.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:  # read-only file system etc. -> console logging only
        logger.warning("File logging disabled: %s", exc)

    logger.propagate = False
    _CONFIGURED = True
