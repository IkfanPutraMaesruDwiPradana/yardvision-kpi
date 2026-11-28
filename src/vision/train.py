"""YOLOv8 transfer learning + ONNX export.

Designed for Google Colab (T4). Locally it only runs the tiny SYNTHETIC
``--sample-check`` training to verify the code path.

Usage::

    python -m src.vision.train --data data/raw/container_damage/data.yaml
    python -m src.vision.train --data <data.yaml> --device cpu --epochs 1 --imgsz 160
    python -m src.vision.train --export-only --weights runs/train/yardvision_yolov8n/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)

# Never let ultralytics pip-install packages at runtime (keeps envs reproducible).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


class TrainingError(RuntimeError):
    """Raised when training or export fails."""


def _maybe_mlflow(cfg: dict[str, Any]) -> Any | None:
    mcfg = cfg.get("tracking", {}).get("mlflow", {})
    if not mcfg.get("enabled"):
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow enabled in config but not installed; skipping tracking")
        return None
    mlflow.set_tracking_uri(str(resolve_path(mcfg.get("tracking_uri", "mlruns"))))
    mlflow.set_experiment(mcfg.get("experiment", "yardvision-kpi"))
    return mlflow


def _sync_ultralytics_mlflow(cfg: dict[str, Any]) -> None:
    """Make Ultralytics' built-in MLflow callback follow ``tracking.mlflow.enabled``."""
    enabled = bool(cfg.get("tracking", {}).get("mlflow", {}).get("enabled", False))
    try:
        from ultralytics.utils import SETTINGS

        if SETTINGS.get("mlflow") != enabled:
            SETTINGS.update({"mlflow": enabled})
            logger.info("Ultralytics MLflow integration set to %s", enabled)
    except Exception as exc:  # settings API differs across versions
        logger.debug("Could not sync ultralytics mlflow setting: %s", exc)


def train_yolo(cfg: dict[str, Any], data_yaml: Path, params: dict[str, Any]) -> Path:
    """Fine-tune YOLOv8 and return the path to ``best.pt``."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise TrainingError("ultralytics is not installed") from exc
    from src.data.prepare_dataset import DatasetPrepError, prepare_data_yaml

    try:
        data_yaml = prepare_data_yaml(Path(data_yaml), seed=int(cfg.get("project", {}).get("seed", 42)))
    except DatasetPrepError as exc:
        raise TrainingError(str(exc)) from exc
    _sync_ultralytics_mlflow(cfg)
    tcfg = {**cfg["vision"]["train"], **{k: v for k, v in params.items() if v is not None}}
    project_dir = resolve_path(tcfg.get("project_dir", "runs/train"))
    logger.info("Training YOLO: %s", {k: tcfg[k] for k in ("base_weights", "epochs", "imgsz", "batch", "device")})
    try:
        model = YOLO(tcfg["base_weights"])
        model.train(
            data=str(data_yaml),
            epochs=int(tcfg["epochs"]),
            imgsz=int(tcfg["imgsz"]),
            batch=int(tcfg["batch"]),
            patience=int(tcfg.get("patience", 15)),
            device=str(tcfg["device"]),
            workers=int(tcfg.get("workers", 2)),
            project=str(project_dir),
            name=tcfg.get("run_name", "yardvision_yolov8n"),
            exist_ok=True,
            seed=int(cfg.get("project", {}).get("seed", 42)),
            plots=bool(tcfg.get("plots", True)),
            verbose=False,
        )
    except Exception as exc:
        raise TrainingError(f"YOLO training failed: {exc}") from exc
    best = project_dir / tcfg.get("run_name", "yardvision_yolov8n") / "weights" / "best.pt"
    if not best.is_file():
        last = best.with_name("last.pt")
        if last.is_file():
            logger.warning("best.pt missing, using last.pt")
            best = last
        else:
            raise TrainingError(f"No weights produced in {best.parent}")
    return best


def validate_yolo(weights: Path, data_yaml: Path, imgsz: int, device: str) -> dict[str, Any]:
    """Run ``model.val`` and return headline + per-class detection metrics."""
    from ultralytics import YOLO

    try:
        metrics = YOLO(str(weights)).val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False, plots=False)
        box = metrics.box
        out: dict[str, Any] = {
            "mAP50": float(box.map50),
            "mAP50_95": float(box.map),
            "precision": float(box.mp),
            "recall": float(box.mr),
        }
        names = metrics.names
        per_class: dict[str, dict[str, float]] = {}
        for i, cls_idx in enumerate(getattr(box, "ap_class_index", [])):
            per_class[str(names[int(cls_idx)])] = {
                "AP50": round(float(box.ap50[i]), 4),
                "AP50_95": round(float(box.ap[i]), 4),
                "precision": round(float(box.p[i]), 4),
                "recall": round(float(box.r[i]), 4),
            }
        out["per_class"] = per_class
        return out
    except Exception as exc:
        logger.error("Validation failed: %s", exc)
        return {}


def export_onnx(cfg: dict[str, Any], weights: Path, out_path: Path | None = None,
                imgsz: int | None = None) -> Path:
    """Export YOLO weights to ONNX and copy the file to ``paths.onnx_model``.

    ``imgsz`` defaults to ``vision.export.imgsz`` (or the training size when that is null),
    so the ONNX input matches the resolution the model was trained on.
    """
    from ultralytics import YOLO

    ecfg = cfg["vision"]["export"]
    size = int(imgsz or ecfg.get("imgsz") or cfg["vision"]["train"].get("imgsz", 640))
    try:
        exported = YOLO(str(weights)).export(
            format="onnx",
            imgsz=size,
            opset=int(ecfg.get("opset", 12)),
            simplify=bool(ecfg.get("simplify", True)),
            dynamic=bool(ecfg.get("dynamic", False)),
        )
    except Exception as exc:
        raise TrainingError(f"ONNX export failed: {exc}") from exc
    target = Path(out_path) if out_path else resolve_path(cfg["paths"]["onnx_model"])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, target)
    logger.info("ONNX model saved to %s", target)
    return target


def run(cfg: dict[str, Any], data_yaml: Path, params: dict[str, Any], onnx_out: Path | None = None,
        metrics_out: Path | None = None) -> dict[str, Any]:
    """Train, validate, export. Returns a summary dict (also written as JSON)."""
    mlflow = _maybe_mlflow(cfg)
    best = train_yolo(cfg, data_yaml, params)
    data_yaml = Path(data_yaml).resolve().with_name("data_resolved.yaml")
    imgsz = int(params.get("imgsz") or cfg["vision"]["train"]["imgsz"])
    device = str(params.get("device") or cfg["vision"]["train"]["device"])
    metrics = validate_yolo(best, data_yaml, imgsz, device)
    onnx_path = export_onnx(cfg, best, onnx_out, imgsz=imgsz)
    summary = {"weights": str(best), "onnx": str(onnx_path), "data_yaml": str(data_yaml),
               "val_metrics": metrics, "params": params}
    out = metrics_out or resolve_path(cfg["paths"]["reports_dir"]) / "train_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    split_report = Path(data_yaml).with_name("split_report.json")
    if split_report.is_file():
        summary["split_report"] = json.loads(split_report.read_text(encoding="utf-8"))
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if mlflow is not None:
        with mlflow.start_run(run_name="yolov8_train"):
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            if metrics:
                mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
            mlflow.log_artifact(str(onnx_path))
    logger.info("Training summary: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8 and export ONNX")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", help="data.yaml path")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--weights", help="weights for --export-only")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    try:
        if args.export_only:
            if not args.weights:
                parser.error("--export-only requires --weights")
            export_onnx(cfg, Path(args.weights))
            return 0
        if not args.data:
            parser.error("--data is required")
        run(cfg, Path(args.data), {"epochs": args.epochs, "imgsz": args.imgsz,
                                   "batch": args.batch, "device": args.device})
    except TrainingError as exc:
        logger.exception("%s", exc)  # full traceback incl. the original ultralytics error
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
