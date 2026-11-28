"""Walk-forward validation: LightGBM vs SeasonalNaive / MovingAverage baselines.

Saves the fitted model (joblib), per-fold metrics (MAE, RMSE, MAPE), a
comparison table and a 14-day forecast with empirical confidence intervals.

Usage::

    python -m src.forecasting.forecaster --series outputs/daily_workload.csv
    python -m src.forecasting.forecaster --source kaggle
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.forecasting.features import feature_columns, make_features, training_matrix, validate_series
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)

MODEL_NAMES: tuple[str, ...] = ("lightgbm", "seasonal_naive", "moving_average")


class ForecastError(RuntimeError):
    """Raised when the series is too short or forecasting fails."""


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y: np.ndarray, p: np.ndarray) -> float:
    """MAPE in percent, ignoring zero actuals (NaN if all actuals are zero)."""
    mask = np.abs(y) > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100.0)


def seasonal_naive(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    if len(history) < season:
        return np.repeat(history[-1], horizon)
    last = history[-season:]
    return np.array([last[k % season] for k in range(horizon)], dtype=float)


def moving_average(history: np.ndarray, horizon: int, window: int) -> np.ndarray:
    return np.repeat(float(np.mean(history[-window:])), horizon)


@dataclass
class LGBMForecaster:
    """Recursive multi-step LightGBM forecaster."""

    target: str
    lags: list[int]
    windows: list[int]
    params: dict[str, Any]
    seed: int = 42
    model: LGBMRegressor | None = None

    def fit(self, history: pd.DataFrame) -> "LGBMForecaster":
        X, y = training_matrix(history, self.target, self.lags, self.windows)
        self.model = LGBMRegressor(random_state=self.seed, **self.params)
        self.model.fit(X, y)
        return self

    def predict(self, history: pd.DataFrame, horizon: int) -> pd.DataFrame:
        if self.model is None:
            raise ForecastError("Model is not fitted")
        work = history[["date", self.target]].copy().reset_index(drop=True)
        cols = feature_columns(self.lags, self.windows)
        preds: list[float] = []
        last_date = pd.to_datetime(work["date"]).max()
        for step in range(1, horizon + 1):
            day = last_date + pd.Timedelta(days=step)
            work = pd.concat([work, pd.DataFrame({"date": [day], self.target: [np.nan]})], ignore_index=True)
            feats = make_features(work, self.target, self.lags, self.windows)
            x = feats.iloc[[-1]][cols].astype(np.float32)
            yhat = float(max(0.0, self.model.predict(x)[0]))
            work.loc[work.index[-1], self.target] = yhat
            preds.append(yhat)
        dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        return pd.DataFrame({"date": dates, "yhat": preds})


def _predictors(cfg_fc: dict[str, Any], target: str, seed: int) -> dict[str, Callable[[pd.DataFrame, int], np.ndarray]]:
    lags, windows = list(cfg_fc["lags"]), list(cfg_fc["rolling_windows"])
    season, ma_w = int(cfg_fc["seasonal_period"]), int(cfg_fc["moving_average_window"])

    def _lgbm(h: pd.DataFrame, n: int) -> np.ndarray:
        f = LGBMForecaster(target, lags, windows, dict(cfg_fc["lightgbm"]), seed).fit(h)
        return f.predict(h, n)["yhat"].to_numpy()

    return {
        "lightgbm": _lgbm,
        "seasonal_naive": lambda h, n: seasonal_naive(h[target].to_numpy(float), n, season),
        "moving_average": lambda h, n: moving_average(h[target].to_numpy(float), n, ma_w),
    }


def walk_forward(series: pd.DataFrame, cfg_fc: dict[str, Any], target: str, seed: int = 42
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window walk-forward CV.

    Returns:
        (fold_metrics, predictions) DataFrames.
    """
    h, n_folds, min_train = int(cfg_fc["horizon"]), int(cfg_fc["n_folds"]), int(cfg_fc["min_train_days"])
    n = len(series)
    cutoffs = [n - (n_folds - i) * h for i in range(n_folds)]
    cutoffs = [c for c in cutoffs if c >= min_train]
    if not cutoffs:
        raise ForecastError(
            f"Series has {n} days; need at least min_train_days + horizon = {min_train + h} for walk-forward"
        )
    if len(cutoffs) < n_folds:
        logger.warning("Only %d/%d folds fit the series length", len(cutoffs), n_folds)
    predictors = _predictors(cfg_fc, target, seed)
    metric_rows, pred_rows = [], []
    for fold, cut in enumerate(cutoffs, start=1):
        train, test = series.iloc[:cut], series.iloc[cut:cut + h]
        y = test[target].to_numpy(float)
        for name, fn in predictors.items():
            p = fn(train, len(test))
            metric_rows.append({"fold": fold, "cutoff": train["date"].iloc[-1], "model": name,
                                "MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)})
            pred_rows += [{"fold": fold, "model": name, "date": d, "step": k + 1, "y": yy, "yhat": pp}
                          for k, (d, yy, pp) in enumerate(zip(test["date"], y, p))]
        logger.info("Fold %d (cutoff %s) done", fold, train["date"].iloc[-1].date())
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean metric per model, sorted by MAE."""
    return (fold_metrics.groupby("model")[["MAE", "RMSE", "MAPE"]].mean()
            .sort_values("MAE").reset_index())


def run_forecasting(series: pd.DataFrame, cfg: dict[str, Any], out_dir: Path | None = None,
                    model_dir: Path | None = None, tag: str = "") -> dict[str, Any]:
    """Full forecasting stage: CV, comparison, final fit and 14-day forecast with CI."""
    fc = cfg["forecasting"]
    target = fc["target"]
    seed = int(cfg.get("project", {}).get("seed", 42))
    series = validate_series(series, target)
    folds, preds = walk_forward(series, fc, target, seed)
    summary = summarize(folds)
    best = str(summary.iloc[0]["model"])
    level = float(fc.get("ci_level", 0.8))
    resid = preds[preds["model"] == best].assign(e=lambda d: d["y"] - d["yhat"])
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    horizon = int(fc["horizon"])

    lgbm = LGBMForecaster(target, list(fc["lags"]), list(fc["rolling_windows"]), dict(fc["lightgbm"]), seed)
    lgbm.fit(series)
    future = lgbm.predict(series, horizon).rename(columns={"yhat": "lightgbm"})
    future["seasonal_naive"] = seasonal_naive(series[target].to_numpy(float), horizon, int(fc["seasonal_period"]))
    future["moving_average"] = moving_average(series[target].to_numpy(float), horizon, int(fc["moving_average_window"]))
    future["yhat"] = future[best]
    # Empirical CI per horizon step from walk-forward residuals of the best model;
    # falls back to pooled residuals when a step has < 3 samples.
    pooled = resid["e"].to_numpy()
    lo, hi = [], []
    for step in range(1, horizon + 1):
        e = resid.loc[resid["step"] == step, "e"].to_numpy()
        e = e if len(e) >= 3 else pooled
        lo.append(np.quantile(e, lo_q))
        hi.append(np.quantile(e, hi_q))
    future["yhat_lower"] = np.clip(future["yhat"].to_numpy() + np.array(lo), 0, None)
    future["yhat_upper"] = np.clip(future["yhat"].to_numpy() + np.array(hi), 0, None)
    future["best_model"] = best

    out_dir = out_dir or resolve_path(cfg["paths"]["outputs_dir"]) / "forecast"
    model_dir = model_dir or resolve_path(cfg["paths"]["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    joblib.dump(lgbm, model_dir / f"lgbm_forecaster{sfx}.joblib")
    folds.to_csv(out_dir / f"cv_fold_metrics{sfx}.csv", index=False)
    preds.to_csv(out_dir / f"cv_predictions{sfx}.csv", index=False)
    summary.to_csv(out_dir / f"model_comparison{sfx}.csv", index=False)
    future.to_csv(out_dir / f"forecast_{horizon}d{sfx}.csv", index=False)
    series.to_csv(out_dir / f"history{sfx}.csv", index=False)
    result = {
        "target": target,
        "n_days": int(len(series)),
        "start": str(series["date"].min().date()),
        "end": str(series["date"].max().date()),
        "n_folds": int(folds["fold"].nunique()),
        "horizon": horizon,
        "best_model": best,
        "ci_level": level,
        "comparison": summary.round(4).to_dict(orient="records"),
        "tag": tag,
    }
    (out_dir / f"forecast_summary{sfx}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _log_mlflow(cfg, result)
    logger.info("Forecasting done. Best model: %s\n%s", best, summary.round(3).to_string(index=False))
    return result


def _log_mlflow(cfg: dict[str, Any], result: dict[str, Any]) -> None:
    mcfg = cfg.get("tracking", {}).get("mlflow", {})
    if not mcfg.get("enabled"):
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(str(resolve_path(mcfg.get("tracking_uri", "mlruns"))))
        mlflow.set_experiment(mcfg.get("experiment", "yardvision-kpi"))
        with mlflow.start_run(run_name=f"forecast_{result.get('tag') or 'run'}"):
            mlflow.log_params({"target": result["target"], "horizon": result["horizon"],
                               "best_model": result["best_model"]})
            for row in result["comparison"]:
                for m in ("MAE", "RMSE", "MAPE"):
                    if row[m] == row[m]:  # skip NaN
                        mlflow.log_metric(f"{row['model']}_{m}", float(row[m]))
    except Exception as exc:  # tracking must never break the pipeline
        logger.warning("MLflow logging skipped: %s", exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward forecasting")
    parser.add_argument("--config", default=None)
    parser.add_argument("--series", help="CSV with 'date' and target columns")
    parser.add_argument("--source", choices=["csv", "kaggle"], default="csv")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    try:
        if args.source == "kaggle":
            from src.data.timeseries import kaggle_forecast_config, load_kaggle_daily_series

            cfg = kaggle_forecast_config(cfg)
            series = load_kaggle_daily_series(cfg)
        else:
            if not args.series:
                parser.error("--series is required for --source csv")
            series = pd.read_csv(args.series)
        run_forecasting(series, cfg, tag=args.tag or args.source)
    except Exception as exc:
        logger.error("Forecasting failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
