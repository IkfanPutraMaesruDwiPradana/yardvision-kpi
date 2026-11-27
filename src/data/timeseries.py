"""Build a daily target series from either detection logs or a downloaded Kaggle CSV."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import resolve_path

logger = logging.getLogger(__name__)


class SeriesError(ValueError):
    """Raised when a daily series cannot be built from the source data."""


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse dates tolerant to mixed formats; timezone-aware values are converted to naive UTC."""
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


def to_daily(df: pd.DataFrame, date_col: str, value_col: str, agg: str = "sum") -> pd.DataFrame:
    """Aggregate ``value_col`` per calendar day and fill missing days with 0.

    Returns:
        DataFrame with columns ``date`` (datetime64, daily, contiguous) and ``value_col``.
    """
    if date_col not in df.columns or value_col not in df.columns:
        raise SeriesError(
            f"Columns '{date_col}'/'{value_col}' not in data. Available: {list(df.columns)}"
        )
    out = df[[date_col, value_col]].copy()
    out[date_col] = parse_dates(out[date_col])
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    n_bad = int(out[date_col].isna().sum())
    if n_bad:
        logger.warning("Dropping %d rows with unparseable dates", n_bad)
    out = out.dropna(subset=[date_col])
    if out.empty:
        raise SeriesError("No valid rows after date parsing")
    daily = (
        out.set_index(date_col)[value_col]
        .resample("D")
        .agg(agg)
        .fillna(0.0)
        .rename(value_col)
        .reset_index()
        .rename(columns={date_col: "date"})
    )
    return daily


def load_kaggle_daily_series(cfg: dict[str, Any], target_name: str | None = None) -> pd.DataFrame:
    """Load the Kaggle CSVs configured in ``datasets.timeseries`` as one daily series."""
    tcfg = cfg["datasets"]["timeseries"]
    date_col, target_col = tcfg.get("date_col"), tcfg.get("target_col")
    if not date_col or not target_col:
        raise SeriesError(
            "datasets.timeseries.date_col / target_col are not set in config.yaml. Run "
            "`python -m src.data.download_opensource --timeseries --inspect` and fill them in."
        )
    folder = resolve_path(tcfg["target_dir"])
    files = sorted(Path(folder).rglob(tcfg.get("file_glob", "*.csv")))
    if not files:
        raise SeriesError(f"No files matching {tcfg.get('file_glob')} in {folder}")
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    for col, val in (tcfg.get("filter") or {}).items():
        if col not in df.columns:
            raise SeriesError(f"Filter column '{col}' not found. Available: {list(df.columns)}")
        df = df[df[col] == val]
    if df.empty:
        raise SeriesError("Series is empty after applying filters")
    daily = to_daily(df, date_col, target_col, tcfg.get("agg", "sum"))
    name = target_name or cfg["forecasting"]["target"]
    return daily.rename(columns={target_col: name})
