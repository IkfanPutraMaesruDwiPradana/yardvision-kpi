"""Automated downloaders for the open-source datasets declared in ``config.yaml``.

* Vision: Roboflow Universe project (YOLOv8 format) via the ``roboflow`` SDK.
* Time series: Kaggle dataset via ``kagglehub``.

Credentials come from ``.env`` (see ``.env.example``). Without credentials the
script exits with a clear message; use ``python -m src.pipeline --sample-check``
to verify the pipeline on SYNTHETIC data first.

Usage::

    python -m src.data.download_opensource --vision
    python -m src.data.download_opensource --timeseries --inspect
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import ConfigError, get_env, load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """Raised when a dataset cannot be downloaded."""


def _parse_version_number(version_obj: Any) -> int | None:
    """Extract an integer version from a Roboflow ``Version`` object or string."""
    raw = getattr(version_obj, "version", version_obj)
    try:
        return int(str(raw).rstrip("/").split("/")[-1])
    except (TypeError, ValueError):
        return None


def download_roboflow(cfg: dict[str, Any]) -> Path:
    """Download the Roboflow Universe dataset declared in ``datasets.vision``.

    Returns:
        Path to the folder containing ``data.yaml``.
    """
    vcfg = cfg["datasets"]["vision"]
    api_key = get_env("ROBOFLOW_API_KEY", required=True)
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise DownloadError("Package 'roboflow' not installed: pip install roboflow") from exc

    target = resolve_path(vcfg["target_dir"])
    target.mkdir(parents=True, exist_ok=True)
    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(vcfg["workspace"]).project(vcfg["project"])
        version_no = vcfg.get("version")
        if version_no is None:
            numbers = [n for n in (_parse_version_number(v) for v in project.versions()) if n]
            if not numbers:
                raise DownloadError(
                    f"No versions found for {vcfg['workspace']}/{vcfg['project']}; "
                    "set datasets.vision.version in config.yaml"
                )
            version_no = max(numbers)
            logger.info("Using latest Roboflow version: %s", version_no)
        dataset = project.version(int(version_no)).download(
            vcfg.get("format", "yolov8"), location=str(target), overwrite=True
        )
    except DownloadError:
        raise
    except Exception as exc:  # roboflow raises generic exceptions
        raise DownloadError(f"Roboflow download failed: {exc}") from exc

    location = Path(getattr(dataset, "location", target))
    data_yaml = location / "data.yaml"
    if not data_yaml.is_file():
        raise DownloadError(f"data.yaml not found in {location}")
    logger.info("Roboflow dataset ready at %s", location)
    return location


def download_kaggle(cfg: dict[str, Any]) -> Path:
    """Download the Kaggle dataset declared in ``datasets.timeseries`` into ``target_dir``."""
    tcfg = cfg["datasets"]["timeseries"]
    get_env("KAGGLE_USERNAME", required=True)
    get_env("KAGGLE_KEY", required=True)
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover
        raise DownloadError("Package 'kagglehub' not installed: pip install kagglehub") from exc
    try:
        cache_path = Path(kagglehub.dataset_download(tcfg["handle"]))
    except Exception as exc:
        raise DownloadError(f"Kaggle download failed for {tcfg['handle']}: {exc}") from exc

    target = resolve_path(tcfg["target_dir"])
    target.mkdir(parents=True, exist_ok=True)
    for item in cache_path.rglob("*"):
        if item.is_file():
            dest = target / item.relative_to(cache_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
    logger.info("Kaggle dataset copied to %s", target)
    return target


def inspect_tabular(folder: Path, file_glob: str = "*.csv", nrows: int = 5000) -> list[dict[str, Any]]:
    """Print ``df.info()``-style summaries so the user can set date/target columns."""
    summaries: list[dict[str, Any]] = []
    files = sorted(folder.rglob(file_glob))
    if not files:
        logger.warning("No files matching %s under %s", file_glob, folder)
    for f in files:
        try:
            df = pd.read_csv(f, nrows=nrows, low_memory=False)
        except Exception as exc:
            logger.error("Cannot read %s: %s", f, exc)
            continue
        info = {
            "file": str(f.relative_to(folder)),
            "rows_sampled": int(len(df)),
            "columns": {c: str(t) for c, t in df.dtypes.items()},
        }
        summaries.append(info)
        print(f"\n=== {info['file']} (first {len(df)} rows sampled) ===")
        df.info()
        print(df.head().to_string())
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download YardVision open-source datasets")
    parser.add_argument("--config", default=None)
    parser.add_argument("--vision", action="store_true", help="Download Roboflow dataset")
    parser.add_argument("--timeseries", action="store_true", help="Download Kaggle dataset")
    parser.add_argument("--inspect", action="store_true", help="Print column info of CSVs")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    if not (args.vision or args.timeseries):
        parser.error("pick at least one of --vision / --timeseries")
    try:
        if args.vision:
            download_roboflow(cfg)
        if args.timeseries:
            folder = download_kaggle(cfg)
            if args.inspect:
                inspect_tabular(folder, cfg["datasets"]["timeseries"].get("file_glob", "*.csv"))
    except (ConfigError, DownloadError) as exc:
        logger.error("%s", exc)
        logger.info("Tip: run `python -m src.pipeline --sample-check` to test with synthetic data.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
