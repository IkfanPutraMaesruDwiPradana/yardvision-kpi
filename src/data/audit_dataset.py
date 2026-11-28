"""Data-quality audit for a YOLO-format dataset.

Checks: corrupt/unreadable images, missing or orphan label files, invalid class
ids, malformed rows, bounding boxes outside [0, 1] or with tiny area, duplicate
boxes, empty images, class imbalance and per-split class distribution.
Writes ``audit_report.json`` and ``audit_report.md``.

Usage::

    python -m src.data.audit_dataset --data data/raw/container_damage/data.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)

SPLIT_KEYS: tuple[str, ...] = ("train", "val", "test")


@dataclass
class SplitAudit:
    """Audit results for one dataset split."""

    split: str
    images_dir: str
    n_images: int = 0
    n_labels: int = 0
    n_boxes: int = 0
    n_empty_images: int = 0
    corrupt_images: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    invalid_class_rows: list[str] = field(default_factory=list)
    malformed_rows: list[str] = field(default_factory=list)
    out_of_bounds_boxes: list[str] = field(default_factory=list)
    tiny_boxes: list[str] = field(default_factory=list)
    duplicate_boxes: list[str] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    image_sizes: dict[str, int] = field(default_factory=dict)


def _resolve_split_dir(base: Path, entry: str | list[str] | None) -> list[Path]:
    if entry is None:
        return []
    entries = entry if isinstance(entry, list) else [entry]
    dirs: list[Path] = []
    for e in entries:
        p = Path(e)
        if not p.is_absolute():
            p = base / p
        # Roboflow exports often use "../train/images"; fall back to base/<name>.
        if not p.exists():
            alt = base / Path(e).relative_to("..") if str(e).startswith("..") else None
            if alt is not None and alt.exists():
                p = alt
        dirs.append(p)
    return dirs


def _label_path_for(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def audit_split(
    split: str,
    images_dir: Path,
    class_names: list[str],
    image_exts: list[str],
    min_box_area: float,
) -> SplitAudit:
    """Audit one split directory (``.../images``) and its sibling ``labels`` dir."""
    res = SplitAudit(split=split, images_dir=str(images_dir))
    if not images_dir.is_dir():
        logger.warning("Split '%s' directory missing: %s", split, images_dir)
        return res
    exts = {e.lower() for e in image_exts}
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)
    res.n_images = len(images)
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    seen_labels: set[Path] = set()
    nc = len(class_names)
    for img_path in images:
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                sizes[f"{im.width}x{im.height}"] += 1
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            res.corrupt_images.append(f"{img_path.name}: {exc}")
            continue
        lbl = _label_path_for(img_path)
        if not lbl.is_file():
            res.missing_labels.append(img_path.name)
            continue
        seen_labels.add(lbl.resolve())
        res.n_labels += 1
        rows = [r.strip() for r in lbl.read_text(encoding="utf-8", errors="replace").splitlines() if r.strip()]
        if not rows:
            res.n_empty_images += 1
        uniq: set[tuple[str, ...]] = set()
        for ln, row in enumerate(rows, start=1):
            tag = f"{lbl.name}:{ln}"
            parts = row.split()
            if len(parts) != 5:  # detection labels only (segmentation polygons are flagged)
                res.malformed_rows.append(f"{tag} ({len(parts)} values)")
                continue
            try:
                cls_id = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:])
            except ValueError:
                res.malformed_rows.append(f"{tag} (non-numeric)")
                continue
            if not 0 <= cls_id < nc:
                res.invalid_class_rows.append(f"{tag} (class {cls_id})")
                continue
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1) or \
                    cx - w / 2 < -1e-3 or cx + w / 2 > 1 + 1e-3 or cy - h / 2 < -1e-3 or cy + h / 2 > 1 + 1e-3:
                res.out_of_bounds_boxes.append(tag)
            if w * h < min_box_area:
                res.tiny_boxes.append(tag)
            key = tuple(parts)
            if key in uniq:
                res.duplicate_boxes.append(tag)
            uniq.add(key)
            counts[class_names[cls_id]] += 1
            res.n_boxes += 1
    labels_dir = _label_path_for(images_dir / "x.jpg").parent
    if labels_dir.is_dir():
        for lbl in labels_dir.rglob("*.txt"):
            if lbl.resolve() not in seen_labels:
                res.orphan_labels.append(lbl.name)
    res.class_counts = {c: int(counts.get(c, 0)) for c in class_names}
    res.image_sizes = dict(sizes.most_common(10))
    return res


def audit_dataset(data_yaml: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the audit on every split listed in ``data.yaml``."""
    data_yaml = Path(data_yaml)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")
    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = meta.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if not names:
        raise ValueError(f"'names' missing in {data_yaml}")
    base = Path(meta.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    acfg = cfg.get("audit", {})
    splits: list[SplitAudit] = []
    for key in SPLIT_KEYS:
        for d in _resolve_split_dir(base, meta.get(key)):
            splits.append(audit_split(key, d, list(names), acfg.get("image_exts", [".jpg", ".png"]),
                                      float(acfg.get("min_box_area", 1e-4))))
    total: Counter[str] = Counter()
    for s in splits:
        total.update(s.class_counts)
    nonzero = [v for v in total.values() if v > 0]
    ratio = (max(nonzero) / min(nonzero)) if nonzero else None
    missing_classes = [c for c in names if total.get(c, 0) == 0]
    issues = sum(
        len(getattr(s, f)) for s in splits for f in (
            "corrupt_images", "missing_labels", "invalid_class_rows", "malformed_rows", "out_of_bounds_boxes")
    )
    config_names = cfg.get("vision", {}).get("class_names", [])
    report = {
        "data_yaml": str(data_yaml),
        "is_synthetic": "synthetic" in str(data_yaml).lower() or "SYNTHETIC" in str(meta.get("note", "")),
        "class_names": list(names),
        "class_names_match_config": list(names) == list(config_names),
        "splits": [asdict(s) for s in splits],
        "total_images": sum(s.n_images for s in splits),
        "total_boxes": sum(s.n_boxes for s in splits),
        "total_class_counts": {c: int(total.get(c, 0)) for c in names},
        "imbalance_ratio": round(ratio, 3) if ratio else None,
        "imbalance_warning": bool(ratio and ratio > float(acfg.get("imbalance_warn_ratio", 5.0))),
        "classes_without_samples": missing_classes,
        "missing_splits": [s.split for s in splits if s.n_images == 0],
        "blocking_issue_count": int(issues),
        "passed": issues == 0 and not missing_classes,
    }
    return report


def _md_list(items: list[str], limit: int = 10) -> str:
    if not items:
        return "0"
    shown = ", ".join(items[:limit])
    return f"{len(items)} (contoh: {shown}{' ...' if len(items) > limit else ''})"


def write_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write the audit report as JSON and Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out_dir / "audit_report.json", out_dir / "audit_report.md"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Dataset Audit Report",
        "",
        f"- data.yaml: `{report['data_yaml']}`",
        f"- Synthetic data: **{report['is_synthetic']}**",
        f"- Total images: {report['total_images']} | total boxes: {report['total_boxes']}",
        f"- Imbalance ratio (max/min): {report['imbalance_ratio']} "
        f"{'(WARNING)' if report['imbalance_warning'] else ''}",
        f"- Classes without samples: {report['classes_without_samples'] or 'none'}",
        f"- Class names match config: {report['class_names_match_config']}",
        f"- Blocking issues: {report['blocking_issue_count']} -> **{'PASSED' if report['passed'] else 'FAILED'}**",
        "",
        "## Class distribution",
        "",
        "| Class | Boxes |",
        "|---|---|",
        *[f"| {c} | {n} |" for c, n in report["total_class_counts"].items()],
        "",
        "## Per split",
    ]
    for s in report["splits"]:
        lines += [
            "",
            f"### {s['split']} (`{s['images_dir']}`)",
            f"- images: {s['n_images']}, labels: {s['n_labels']}, boxes: {s['n_boxes']}, empty: {s['n_empty_images']}",
            f"- corrupt images: {_md_list(s['corrupt_images'])}",
            f"- missing labels: {_md_list(s['missing_labels'])}",
            f"- orphan labels: {_md_list(s['orphan_labels'])}",
            f"- invalid class rows: {_md_list(s['invalid_class_rows'])}",
            f"- malformed rows: {_md_list(s['malformed_rows'])}",
            f"- out-of-bounds boxes: {_md_list(s['out_of_bounds_boxes'])}",
            f"- tiny boxes: {_md_list(s['tiny_boxes'])}",
            f"- duplicate boxes: {_md_list(s['duplicate_boxes'])}",
        ]
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Audit reports written: %s, %s", jpath, mpath)
    return jpath, mpath


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a YOLO dataset")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--out", default=None, help="Output dir (default: reports/)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    try:
        report = audit_dataset(Path(args.data), cfg)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    write_reports(report, Path(args.out) if args.out else resolve_path(cfg["paths"]["reports_dir"]))
    logger.info("Audit passed=%s, issues=%d", report["passed"], report["blocking_issue_count"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
