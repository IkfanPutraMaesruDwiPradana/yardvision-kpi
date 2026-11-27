"""CPU-friendly ONNX inference for YOLOv8 detection models (images & video).

Outputs annotated media plus ``detection_logs.parquet`` with one row per
detection; inspected units (images / sampled video frames) without any
detection are kept as a row with ``class_name = None`` so the KPI engine can
compute damage rates.

Usage::

    python -m src.vision.infer --source path/to/images_or_video --out outputs/inference
"""
from __future__ import annotations

import argparse
import ast
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})
LOG_COLUMNS: list[str] = [
    "source", "unit_id", "frame_idx", "timestamp", "class_id", "class_name",
    "confidence", "x1", "y1", "x2", "y2",
]


class InferenceError(RuntimeError):
    """Raised when the ONNX model cannot be loaded or run."""


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original pixels


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize with unchanged aspect ratio and pad to ``size x size`` (Ultralytics style)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


class OnnxYoloDetector:
    """Minimal YOLOv8 ONNX detector using onnxruntime on CPU."""

    def __init__(self, model_path: str | Path, class_names: list[str] | None = None,
                 conf_threshold: float = 0.25, iou_threshold: float = 0.45, imgsz: int | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise InferenceError("onnxruntime is not installed") from exc
        path = Path(model_path)
        if not path.is_file():
            raise InferenceError(
                f"ONNX model not found: {path}. Train on Colab (notebooks/01_train_yolov8_colab.ipynb) "
                "and place the exported .onnx there, or run `python -m src.pipeline --sample-check`."
            )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise InferenceError(f"Cannot load ONNX model {path}: {exc}") from exc
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        static = shape[2] if isinstance(shape[2], int) else None
        self.imgsz = int(static or imgsz or 640)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.class_names = self._names_from_meta(meta) or list(class_names or [])
        self.conf = float(conf_threshold)
        self.iou = float(iou_threshold)
        logger.info("Loaded ONNX %s (imgsz=%d, classes=%s)", path.name, self.imgsz, self.class_names)

    @staticmethod
    def _names_from_meta(meta: dict[str, str]) -> list[str]:
        raw = meta.get("names")
        if not raw:
            return []
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
        if isinstance(parsed, dict):
            return [str(parsed[k]) for k in sorted(parsed)]
        return [str(x) for x in parsed]

    def _name(self, cls_id: int) -> str:
        return self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else f"class_{cls_id}"

    def predict(self, img_bgr: np.ndarray) -> list[Detection]:
        """Run detection on one BGR image."""
        if img_bgr is None or img_bgr.size == 0:
            raise InferenceError("Empty image passed to predict()")
        padded, ratio, (dx, dy) = letterbox(img_bgr, self.imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        try:
            out = self.session.run(None, {self.input_name: blob})[0]
        except Exception as exc:
            raise InferenceError(f"ONNX inference failed: {exc}") from exc
        preds = np.squeeze(out, 0)
        n_attr = 4 + len(self.class_names) if self.class_names else None
        if n_attr is not None and preds.shape[0] == n_attr and preds.shape[1] != n_attr:
            preds = preds.T  # (4+nc, N) -> (N, 4+nc)
        elif n_attr is None and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        scores_all = preds[:, 4:]
        if scores_all.shape[1] == 0:
            return []
        cls_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(cls_ids)), cls_ids]
        keep = scores >= self.conf
        if not np.any(keep):
            return []
        boxes, scores, cls_ids = preds[keep, :4], scores[keep], cls_ids[keep]
        xywh = boxes.copy()
        xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), cls_ids.tolist(), self.conf, self.iou) \
            if hasattr(cv2.dnn, "NMSBoxesBatched") else cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.iou)
        h, w = img_bgr.shape[:2]
        dets: list[Detection] = []
        for i in np.array(idx).reshape(-1):
            x, y, bw, bh = xywh[i]
            x1 = float(np.clip((x - dx) / ratio, 0, w))
            y1 = float(np.clip((y - dy) / ratio, 0, h))
            x2 = float(np.clip((x + bw - dx) / ratio, 0, w))
            y2 = float(np.clip((y + bh - dy) / ratio, 0, h))
            cid = int(cls_ids[i])
            dets.append(Detection(cid, self._name(cid), float(scores[i]), (x1, y1, x2, y2)))
        return dets


def annotate(img: np.ndarray, dets: Iterable[Detection]) -> np.ndarray:
    """Draw boxes and labels on a copy of ``img``."""
    out = img.copy()
    palette = [(0, 0, 255), (0, 128, 255), (0, 200, 200), (0, 200, 0), (255, 0, 0), (200, 0, 200)]
    for d in dets:
        color = palette[d.class_id % len(palette)]
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{d.class_name} {d.confidence:.2f}"
        cv2.putText(out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def _rows(source: str, unit_id: str, frame_idx: int, ts: str, dets: list[Detection]) -> list[dict[str, Any]]:
    if not dets:
        return [{"source": source, "unit_id": unit_id, "frame_idx": frame_idx, "timestamp": ts,
                 "class_id": None, "class_name": None, "confidence": None,
                 "x1": None, "y1": None, "x2": None, "y2": None}]
    return [{"source": source, "unit_id": unit_id, "frame_idx": frame_idx, "timestamp": ts,
             "class_id": d.class_id, "class_name": d.class_name, "confidence": d.confidence,
             "x1": d.box[0], "y1": d.box[1], "x2": d.box[2], "y2": d.box[3]} for d in dets]


def infer_image(detector: OnnxYoloDetector, path: Path, out_dir: Path | None) -> list[dict[str, Any]]:
    """Detect on one image file; optionally save the annotated copy."""
    img = cv2.imread(str(path))
    if img is None:
        logger.warning("Unreadable image skipped: %s", path)
        return []
    dets = detector.predict(img)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{path.stem}_annotated.jpg"), annotate(img, dets))
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    return _rows(str(path.name), path.stem, 0, ts, dets)


def infer_video(detector: OnnxYoloDetector, path: Path, out_dir: Path | None,
                frame_stride: int = 5, max_frames: int = 600) -> list[dict[str, Any]]:
    """Detect on every ``frame_stride``-th frame; optionally write an annotated MP4."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise InferenceError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / frame_stride), (w, h))
    base_ts = datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    idx = processed = 0
    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, frame_stride) == 0:
                dets = detector.predict(frame)
                ts = (base_ts + pd.Timedelta(seconds=idx / fps)).isoformat()
                rows += _rows(path.name, f"{path.stem}_f{idx:06d}", idx, ts, dets)
                if writer is not None:
                    writer.write(annotate(frame, dets))
                processed += 1
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    logger.info("Video %s: %d frames processed", path.name, processed)
    return rows


def run_inference(cfg: dict[str, Any], source: Path, out_dir: Path | None = None,
                  model_path: Path | None = None, logs_path: Path | None = None) -> pd.DataFrame:
    """Run inference on a file or folder and write ``detection_logs.parquet``."""
    icfg = cfg["vision"]["infer"]
    detector = OnnxYoloDetector(
        model_path or resolve_path(cfg["paths"]["onnx_model"]),
        class_names=cfg["vision"].get("class_names"),
        conf_threshold=icfg.get("conf_threshold", 0.25),
        iou_threshold=icfg.get("iou_threshold", 0.45),
        imgsz=icfg.get("imgsz", 640),
    )
    source = Path(source)
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for f in files:
        ext = f.suffix.lower()
        if ext in IMAGE_EXTS:
            rows += infer_image(detector, f, out_dir)
        elif ext in VIDEO_EXTS:
            rows += infer_video(detector, f, out_dir, int(icfg.get("video_frame_stride", 5)),
                                int(icfg.get("max_video_frames", 600)))
    df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    df["class_id"] = df["class_id"].astype("Int64")
    logs_path = logs_path or resolve_path(cfg["paths"]["detection_logs"])
    logs_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(logs_path, index=False)
    logger.info("Inference: %d units, %d detections in %.2fs -> %s",
                df["unit_id"].nunique() if len(df) else 0, int(df["class_name"].notna().sum()),
                time.perf_counter() - t0, logs_path)
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ONNX inference on images/video")
    parser.add_argument("--config", default=None)
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default="outputs/inference")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    try:
        run_inference(cfg, Path(args.source), resolve_path(args.out),
                      Path(args.model) if args.model else None)
    except InferenceError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
