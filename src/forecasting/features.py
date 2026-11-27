"""Feature engineering for daily series: lags, rolling statistics, calendar.

All rolling statistics use ``shift(1)`` so a row never sees its own target
(no look-ahead leakage).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.data.timeseries import parse_dates

CALENDAR_FEATURES: tuple[str, ...] = ("dow", "is_weekend", "month", "day_of_month", "day_of_year", "week_of_year")


class FeatureError(ValueError):
    """Raised when the input series is malformed."""


def validate_series(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return a sorted, de-duplicated, gap-free daily series with columns ``date`` and ``target``."""
    if "date" not in df.columns or target not in df.columns:
        raise FeatureError(f"Series needs 'date' and '{target}' columns; got {list(df.columns)}")
    out = df[["date", target]].copy()
    out["date"] = parse_dates(out["date"]).dt.floor("D")
    out[target] = pd.to_numeric(out[target], errors="coerce")
    out = out.dropna(subset=["date"]).groupby("date", as_index=False)[target].sum(min_count=1)
    if out.empty:
        raise FeatureError("Series is empty")
    full = pd.date_range(out["date"].min(), out["date"].max(), freq="D")
    out = out.set_index("date").reindex(full).rename_axis("date").reset_index()
    n_missing = int(out[target].isna().sum())
    if n_missing:
        out[target] = out[target].interpolate(limit_direction="both")
    return out


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["date"])
    df = df.copy()
    df["dow"] = d.dt.dayofweek
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["month"] = d.dt.month
    df["day_of_month"] = d.dt.day
    df["day_of_year"] = d.dt.dayofyear
    df["week_of_year"] = d.dt.isocalendar().week.astype(int).to_numpy()
    return df


def make_features(df: pd.DataFrame, target: str, lags: Sequence[int], windows: Sequence[int]) -> pd.DataFrame:
    """Add lag / rolling / calendar features. Rows with NaN target are allowed (future rows)."""
    out = add_calendar(df)
    y = out[target]
    for lag in lags:
        out[f"lag_{lag}"] = y.shift(int(lag))
    shifted = y.shift(1)
    for w in windows:
        roll = shifted.rolling(int(w), min_periods=max(2, int(w) // 2))
        out[f"roll_mean_{w}"] = roll.mean()
        out[f"roll_std_{w}"] = roll.std()
        out[f"roll_min_{w}"] = roll.min()
        out[f"roll_max_{w}"] = roll.max()
    out["ewm_7"] = shifted.ewm(span=7, adjust=False).mean()
    return out


def feature_columns(lags: Sequence[int], windows: Sequence[int]) -> list[str]:
    cols = list(CALENDAR_FEATURES) + [f"lag_{lag}" for lag in lags]
    for w in windows:
        cols += [f"roll_mean_{w}", f"roll_std_{w}", f"roll_min_{w}", f"roll_max_{w}"]
    return cols + ["ewm_7"]


def training_matrix(df: pd.DataFrame, target: str, lags: Sequence[int],
                    windows: Sequence[int]) -> tuple[pd.DataFrame, pd.Series]:
    """Feature matrix X and target y with warm-up rows (NaN lags) dropped."""
    feats = make_features(df, target, lags, windows)
    cols = feature_columns(lags, windows)
    mask = feats[cols].notna().all(axis=1) & feats[target].notna()
    if not mask.any():
        raise FeatureError("Not enough history to build lag features; need > max(lags) days")
    return feats.loc[mask, cols].astype(np.float32), feats.loc[mask, target].astype(float)
