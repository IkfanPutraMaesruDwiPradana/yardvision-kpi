"""Normalise a Roboflow/YOLO ``data.yaml`` before training.

Roboflow exports differ: split paths may be ``../train/images``, ``train/images``
or absolute, and some versions ship without a ``valid`` split. This module
resolves every split to an existing absolute directory and, when no validation
split exists, falls back to ``test`` or carves a reproducible hold-out from
``train`` (files are moved, so train and val never overlap). The result is
written to ``data_resolved.yaml`` next to the original file.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "val": ("valid", "val", "validation"),
    "test": ("test",),
}


class DatasetPrepError(RuntimeError):
    """Raised when the dataset cannot be made trainable."""


def _candidates(base: Path, entry: str) -> list[Path]:
    p = Path(entry)
    if p.is_absolute():
        return [p]
    out = [(base / p).resolve()]
    stripped = entry
    while stripped.startswith("../") or stripped.startswith("..\\"):
        stripped = stripped[3:]
    out.append((base / stripped).resolve())
    return out


def _resolve_split(base: Path, entry: Any, key: str) -> Path | None:
    entries = entry if isinstance(entry, list) else ([entry] if entry else [])
    for e in entries:
        for c in _candidates(base, str(e)):
            if c.is_dir() and _has_images(c):
                return c
    for alias in SPLIT_ALIASES[key]:  # conventional Roboflow folder names
        c = base / alias / "images"
        if c.is_dir() and _has_images(c):
            return c.resolve()
    return None


def _has_images(folder: Path) -> bool:
    return any(p.suffix.lower() in IMAGE_EXTS for p in folder.iterdir() if p.is_file())


def _carve_val_from_train(train_dir: Path, base: Path, fraction: float, seed: int) -> Path:
    images = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(images) < 10:
        raise DatasetPrepError(f"Only {len(images)} training images; cannot create a validation split")
    n_val = max(1, int(round(len(images) * fraction)))
    rng = random.Random(seed)
    chosen = rng.sample(images, n_val)
    val_img = base / "valid_auto" / "images"
    val_lbl = base / "valid_auto" / "labels"
    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)
    train_lbl = train_dir.parent / "labels"
    for img in chosen:
        shutil.move(str(img), val_img / img.name)
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.is_file():
            shutil.move(str(lbl), val_lbl / lbl.name)
    logger.warning("No validation split found: moved %d/%d train images to %s", n_val, len(images), val_img)
    return val_img.resolve()


def _hashes(folder: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in folder.iterdir():
        if p.suffix.lower() in IMAGE_EXTS:
            out[hashlib.md5(p.read_bytes()).hexdigest()] = p.name
    return out


def split_overlap_report(splits: dict[str, Path | None]) -> dict[str, Any]:
    """Count images per split and exact-duplicate images shared between splits (leakage check)."""
    hashes = {k: _hashes(v) for k, v in splits.items() if v is not None}
    report: dict[str, Any] = {"dirs": {k: str(v) for k, v in splits.items() if v is not None},
                              "n_images": {k: len(h) for k, h in hashes.items()}, "exact_duplicates": {}}
    keys = list(hashes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if splits[a] == splits[b]:
                continue
            shared = set(hashes[a]) & set(hashes[b])
            report["exact_duplicates"][f"{a}-{b}"] = len(shared)
            if shared:
                logger.warning("LEAKAGE: %d identical images in both %s and %s", len(shared), a, b)
    return report


def prepare_data_yaml(data_yaml: Path, val_fraction: float = 0.15, seed: int = 42) -> Path:
    """Return the path of a ``data_resolved.yaml`` with absolute, existing split dirs."""
    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.is_file():
        raise DatasetPrepError(f"data.yaml not found: {data_yaml}")
    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base = data_yaml.parent
    if meta.get("path"):
        p = Path(meta["path"])
        base = p if p.is_absolute() else (data_yaml.parent / p).resolve()

    # A previous run may already have carved valid_auto/ out of train.
    train = _resolve_split(base, meta.get("train"), "train")
    if train is None:
        raise DatasetPrepError(f"Training images not found for {data_yaml} (train: {meta.get('train')})")
    val = _resolve_split(base, meta.get("val"), "val")
    if val is None and (base / "valid_auto" / "images").is_dir():
        val = (base / "valid_auto" / "images").resolve()
    test = _resolve_split(base, meta.get("test"), "test")
    if val is None and test is not None:
        logger.warning("No validation split found: using the test split (%s) for validation", test)
        val = test
    if val is None:
        val = _carve_val_from_train(train, base, val_fraction, seed)

    names = meta.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if not names:
        raise DatasetPrepError(f"'names' missing in {data_yaml}")
    resolved = {"path": str(base), "train": str(train), "val": str(val), "nc": len(names), "names": list(names)}
    if test is not None:
        resolved["test"] = str(test)
    report = split_overlap_report({"train": train, "val": val, "test": test})
    report["val_source"] = "valid" if val.parent.name in SPLIT_ALIASES["val"] else val.parent.name
    data_yaml.with_name("split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out = data_yaml.with_name("data_resolved.yaml")
    out.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    logger.info("Resolved dataset: train=%s | val=%s | test=%s -> %s", train, val, test, out)
    return out
