"""SYNTHETIC data generators used ONLY by ``--sample-check`` and tests.

Nothing produced here represents real containers or real maintenance workload.
Every artifact is written under a folder/file name containing ``synthetic``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

SYNTHETIC_TAG = "SYNTHETIC - not real data"


def _draw_container(rng: np.random.Generator, size: int) -> np.ndarray:
    """Draw a corrugated container wall with a random paint colour."""
    color = rng.integers(40, 220, size=3).tolist()
    img = np.full((size, size, 3), color, dtype=np.uint8)
    step = max(4, size // 20)
    for x in range(0, size, step):
        shade = [max(0, c - 25) for c in color]
        cv2.line(img, (x, 0), (x, size), shade, max(1, step // 3))
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _draw_damage(img: np.ndarray, cls_id: int, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Draw one damage-like shape; return a YOLO bbox (cx, cy, w, h) normalised."""
    s = img.shape[0]
    w = int(rng.integers(s // 8, s // 3))
    h = int(rng.integers(s // 8, s // 3))
    x1 = int(rng.integers(0, s - w))
    y1 = int(rng.integers(0, s - h))
    cx, cy = x1 + w // 2, y1 + h // 2
    if cls_id == 0:  # deframe: bent diagonal bar
        cv2.line(img, (x1, y1), (x1 + w, y1 + h), (20, 20, 20), max(2, s // 40))
        cv2.line(img, (x1, y1 + h), (x1 + w, y1), (60, 60, 60), max(2, s // 60))
    elif cls_id == 1:  # hole: dark ellipse
        cv2.ellipse(img, (cx, cy), (w // 2, h // 2), 0, 0, 360, (5, 5, 5), -1)
    elif cls_id == 2:  # major dent: big shaded ellipse
        cv2.ellipse(img, (cx, cy), (w // 2, h // 2), 0, 0, 360, (200, 200, 200), -1)
        cv2.ellipse(img, (cx, cy), (w // 3, h // 3), 0, 0, 360, (120, 120, 120), -1)
    elif cls_id == 3:  # minor dent: small ring
        cv2.ellipse(img, (cx, cy), (w // 2, h // 2), 0, 0, 360, (230, 230, 230), max(1, s // 80))
    else:  # rust: orange-brown blotch
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), (30, 80, 160), -1)
    return cx / s, cy / s, w / s, h / s


def make_synthetic_yolo_dataset(
    out_dir: Path,
    class_names: list[str],
    n_train: int = 40,
    n_val: int = 12,
    img_size: int = 160,
    seed: int = 42,
    empty_fraction: float = 0.2,
) -> Path:
    """Create a small YOLO-format dataset of SYNTHETIC container images.

    Returns:
        Path to the generated ``data.yaml``.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for split, n in (("train", n_train), ("valid", n_val)):
        img_dir = out_dir / split / "images"
        lbl_dir = out_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = _draw_container(rng, img_size)
            lines: list[str] = []
            if rng.random() > empty_fraction:
                for _ in range(int(rng.integers(1, 3))):
                    cls_id = int(rng.integers(0, len(class_names)))
                    cx, cy, w, h = _draw_damage(img, cls_id, rng)
                    lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            name = f"synthetic_{split}_{i:04d}"
            if not cv2.imwrite(str(img_dir / f"{name}.jpg"), img):
                raise OSError(f"Failed to write {img_dir / name}.jpg")
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                "train": "train/images",
                "val": "valid/images",
                "nc": len(class_names),
                "names": list(class_names),
                "note": SYNTHETIC_TAG,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "README_SYNTHETIC.txt").write_text(
        f"{SYNTHETIC_TAG}. Generated for pipeline smoke tests only.\n", encoding="utf-8"
    )
    logger.info("Synthetic YOLO dataset written to %s", out_dir)
    return data_yaml


def make_synthetic_video(out_path: Path, n_frames: int = 30, size: int = 160, fps: int = 10, seed: int = 7) -> Path:
    """Write a short SYNTHETIC MP4 that pans over generated container walls."""
    rng = np.random.default_rng(seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    if not writer.isOpened():
        raise OSError(f"Cannot open video writer for {out_path}")
    try:
        for i in range(n_frames):
            img = _draw_container(rng, size)
            if i % 3 != 0:
                _draw_damage(img, int(rng.integers(0, 5)), rng)
            writer.write(img)
    finally:
        writer.release()
    return out_path


def make_synthetic_workload_series(days: int = 365, start: str = "2025-01-01", seed: int = 42,
                                   target: str = "maintenance_hours") -> pd.DataFrame:
    """SYNTHETIC daily maintenance-hours series with trend + weekly seasonality + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    t = np.arange(days)
    weekly = np.array([1.15, 1.10, 1.05, 1.0, 0.95, 0.70, 0.55])[dates.dayofweek]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * t / 365.25)
    level = 40 + 0.03 * t
    y = level * weekly * yearly + rng.normal(0, 3, days)
    return pd.DataFrame({"date": dates, target: np.clip(y, 0, None).round(2), "is_synthetic": True})
