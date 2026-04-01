from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path


def setup_logger() -> logging.Logger:
    """Create the shared application logger with console output and ticker log support."""

    logger = logging.getLogger("moving_block_bootstrap")
    if getattr(logger, "_mbb_configured", False):
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger._mbb_configured = True  # type: ignore[attr-defined]
    logger._mbb_session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # type: ignore[attr-defined]
    logger._mbb_ticker_handlers = {}  # type: ignore[attr-defined]

    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def ensure_ticker_logger(logger: logging.Logger, ticker: str) -> None:
    """Attach a per-ticker file handler if it has not been added for the current run."""

    handlers: dict[str, logging.Handler] = getattr(logger, "_mbb_ticker_handlers", {})
    if ticker in handlers:
        return

    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    session_timestamp = getattr(logger, "_mbb_session_timestamp", datetime.now().strftime("%Y%m%d_%H%M%S"))
    file_path = logs_dir / f"{ticker}_{session_timestamp}.log"
    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(file_handler)
    handlers[ticker] = file_handler
    logger._mbb_ticker_handlers = handlers  # type: ignore[attr-defined]

