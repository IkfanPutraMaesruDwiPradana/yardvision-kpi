"""Structured logging setup (plain text or JSON lines)."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    json_format: bool = False,
) -> None:
    """Configure the root logger once (idempotent)."""
    global _CONFIGURED
    root = logging.getLogger()
    root.setLevel(level if isinstance(level, int) else level.upper())
    if _CONFIGURED:
        return
    fmt: logging.Formatter = (
        JsonFormatter()
        if json_format
        else logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    if log_file:
        try:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError as exc:
            root.warning("Cannot open log file %s: %s", log_file, exc)
    for noisy in ("matplotlib", "PIL", "urllib3", "h5py"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def setup_from_config(cfg: dict[str, Any]) -> None:
    """Configure logging from the ``logging`` section of the config."""
    from src.utils.config import resolve_path

    log_cfg = cfg.get("logging", {}) or {}
    log_file = log_cfg.get("file")
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=resolve_path(log_file) if log_file else None,
        json_format=bool(log_cfg.get("json", False)),
    )


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)
