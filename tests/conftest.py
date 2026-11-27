"""Pytest fixtures shared across tests."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402


@pytest.fixture()
def cfg(tmp_path: Path) -> dict[str, Any]:
    """Project config with all output paths redirected into ``tmp_path``."""
    return load_config(overrides={
        "paths": {
            "sample_dir": str(tmp_path / "sample_synthetic"),
            "models_dir": str(tmp_path / "models"),
            "outputs_dir": str(tmp_path / "outputs"),
            "reports_dir": str(tmp_path / "reports"),
            "onnx_model": str(tmp_path / "models" / "missing.onnx"),
            "detection_logs": str(tmp_path / "outputs" / "detection_logs.parquet"),
        },
        "forecasting": {"n_folds": 2, "synthetic_days": 200, "lightgbm": {"n_estimators": 60}},
        "tracking": {"mlflow": {"enabled": False}},
    }, load_env=False)
