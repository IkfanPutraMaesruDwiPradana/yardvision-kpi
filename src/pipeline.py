"""One-command orchestrator for YardVision KPI.

Examples::

    # Verify the whole pipeline on SYNTHETIC data (no credentials needed)
    python -m src.pipeline --sample-check

    # Real run after downloading data and placing the Colab-trained ONNX model
    python -m src.pipeline --stages audit,infer,kpi,forecast --source data/inspection_media --forecast-source kaggle
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.audit_dataset import audit_dataset, write_reports
from src.data.synthetic import (SYNTHETIC_TAG, make_synthetic_video, make_synthetic_workload_series,
                                make_synthetic_yolo_dataset)
from src.forecasting.forecaster import run_forecasting
from src.kpi.engine import KPIEngine
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_from_config

logger = logging.getLogger(__name__)

ALL_STAGES: tuple[str, ...] = ("download", "audit", "train", "infer", "kpi", "forecast")


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def sample_check(cfg: dict[str, Any], skip_vision: bool = False) -> dict[str, Any]:
    """Run every stage end-to-end on SYNTHETIC data and write a labelled report."""
    t0 = time.perf_counter()
    sample_root = resolve_path(cfg["paths"]["sample_dir"])
    out_root = resolve_path(cfg["paths"]["outputs_dir"]) / "sample_check"
    rep_root = resolve_path(cfg["paths"]["reports_dir"]) / "sample_check"
    status: dict[str, Any] = {"label": SYNTHETIC_TAG, "stages": {}}
    names = list(cfg["vision"]["class_names"])

    data_yaml = make_synthetic_yolo_dataset(sample_root / "yolo", names, seed=int(cfg["project"]["seed"]))
    make_synthetic_video(sample_root / "media" / "synthetic_inspection.mp4")  # consumed by the infer stage
    status["stages"]["synthetic_data"] = "ok"

    report = audit_dataset(data_yaml, cfg)
    write_reports(report, rep_root)
    status["stages"]["audit"] = "ok" if report["passed"] else "issues_found"
    status["audit"] = {k: report[k] for k in ("total_images", "total_boxes", "total_class_counts",
                                              "imbalance_ratio", "blocking_issue_count", "passed")}

    logs: pd.DataFrame | None = None
    if not skip_vision:
        from src.vision.infer import run_inference
        from src.vision.train import run as train_run

        st = cfg["vision"]["sample_train"]
        cfg_v = {**cfg, "vision": {**cfg["vision"], "export": {**cfg["vision"]["export"], "imgsz": st["imgsz"]},
                                   "train": {**cfg["vision"]["train"], "project_dir": "runs/sample_check",
                                             "run_name": "synthetic_yolov8n", "plots": False}}}
        onnx_path = resolve_path(cfg["paths"]["models_dir"]) / "sample_check_synthetic.onnx"
        summary = train_run(cfg_v, data_yaml, {k: st[k] for k in ("epochs", "imgsz", "batch", "device", "workers")},
                            onnx_out=onnx_path, metrics_out=rep_root / "train_metrics_synthetic.json")
        status["stages"]["train_export"] = "ok"
        status["train_val_metrics_synthetic"] = summary["val_metrics"]
        cfg_i = {**cfg, "vision": {**cfg["vision"], "infer": {**cfg["vision"]["infer"], "imgsz": st["imgsz"],
                                                               "conf_threshold": 0.01, "video_frame_stride": 2}}}
        media = sample_root / "media"
        for img in sorted((sample_root / "yolo" / "valid" / "images").glob("*.jpg")):
            (media / img.name).write_bytes(img.read_bytes())
        logs = run_inference(cfg_i, media, out_root / "annotated", onnx_path,
                             out_root / "detection_logs_synthetic.parquet")
        status["stages"]["infer"] = "ok"
    else:
        status["stages"]["train_export"] = status["stages"]["infer"] = "skipped"

    engine = KPIEngine(cfg["kpi"])
    label_logs = _synthetic_logs_from_labels(sample_root / "yolo" / "valid", names)
    status["kpi_synthetic_labels"] = engine.compute(label_logs).to_dict()
    if logs is not None and not logs.empty:
        status["kpi_synthetic_detections"] = engine.compute(logs).to_dict()
    else:
        logs = label_logs
    _write_json({"label": SYNTHETIC_TAG, "from_ground_truth_labels": status["kpi_synthetic_labels"],
                 "from_detections": status.get("kpi_synthetic_detections")},
                out_root / "kpi_summary_synthetic.json")
    engine.per_unit(label_logs).to_csv(out_root / "kpi_per_unit_synthetic_labels.csv", index=False)
    status["stages"]["kpi"] = "ok"

    series = make_synthetic_workload_series(int(cfg["forecasting"].get("synthetic_days", 365)),
                                            target=cfg["forecasting"]["target"])
    fc = run_forecasting(series, cfg, out_dir=out_root / "forecast",
                         model_dir=resolve_path(cfg["paths"]["models_dir"]), tag="synthetic")
    status["stages"]["forecast"] = "ok"
    status["forecast_synthetic"] = fc
    status["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _write_json(status, rep_root / "sample_check_status.json")
    _write_sample_md(status, rep_root / "SAMPLE_CHECK_REPORT.md")
    logger.info("SAMPLE CHECK finished in %.1fs. Report: %s", status["elapsed_sec"], rep_root)
    return status


def _synthetic_logs_from_labels(split_dir: Path, names: list[str]) -> pd.DataFrame:
    rows = []
    for lbl in sorted((split_dir / "labels").glob("*.txt")):
        lines = [ln.split() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            rows.append({"source": lbl.stem, "unit_id": lbl.stem, "class_name": None, "confidence": None,
                         "timestamp": pd.Timestamp("2025-01-01").isoformat()})
        for parts in lines:
            rows.append({"source": lbl.stem, "unit_id": lbl.stem, "class_name": names[int(parts[0])],
                         "confidence": 1.0, "timestamp": pd.Timestamp("2025-01-01").isoformat()})
    return pd.DataFrame(rows)


def _write_sample_md(status: dict[str, Any], path: Path) -> None:
    fc = status["forecast_synthetic"]
    kpi_rows = []
    for title, key in (("Ground-truth label sintetis", "kpi_synthetic_labels"),
                       ("Deteksi model 1-epoch (sintetis)", "kpi_synthetic_detections")):
        k = status.get(key)
        if k:
            kpi_rows.append(f"| {title} | {k['n_units']} | {k['n_detections']} | {k['damage_rate_pct']} | "
                            f"{k['severity_index']} | {k['estimated_repair_cost_usd']} | {k['estimated_downtime_hours']} |")
    lines = [
        "# Sample Check Report — DATA SINTETIS",
        "",
        "> Semua angka di bawah berasal dari data **SINTETIS** yang dibangkitkan oleh `src/data/synthetic.py`.",
        "> Angka ini hanya membuktikan pipeline berjalan; **bukan** performa model atau KPI riil.",
        "",
        f"- Waktu eksekusi: {status['elapsed_sec']} detik",
        f"- Status tahap: `{status['stages']}`",
        "",
        "## Audit (sintetis)",
        f"- Gambar: {status['audit']['total_images']}, box: {status['audit']['total_boxes']}, "
        f"imbalance ratio: {status['audit']['imbalance_ratio']}, issues: {status['audit']['blocking_issue_count']}",
        "",
        "## KPI (sintetis, tarif = asumsi config)",
        "",
        "| Input | Unit | Deteksi | damage_rate_pct | severity_index | repair_cost_usd | downtime_hours |",
        "|---|---|---|---|---|---|---|",
        *kpi_rows,
        "",
        f"## Forecasting walk-forward (sintetis, {fc['n_folds']} fold x {fc['horizon']} hari)",
        "",
        "| Model | MAE | RMSE | MAPE (%) |",
        "|---|---|---|---|",
        *[f"| {r['model']} | {r['MAE']:.3f} | {r['RMSE']:.3f} | {r['MAPE']:.2f} |" for r in fc["comparison"]],
        "",
        f"Model terbaik (MAE): **{fc['best_model']}**",
    ]
    if status.get("train_val_metrics_synthetic"):
        lines += ["", "## YOLO 1-epoch pada gambar sintetis (bukan metrik model riil)",
                  f"`{status['train_val_metrics_synthetic']}`"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stages(cfg: dict[str, Any], stages: list[str], source: Path | None, forecast_source: str,
               data_yaml: Path | None) -> int:
    """Run selected real-data stages."""
    from src.data import download_opensource as dl

    logs_path = resolve_path(cfg["paths"]["detection_logs"])
    out_root = resolve_path(cfg["paths"]["outputs_dir"])
    if "download" in stages:
        data_yaml = dl.download_roboflow(cfg) / "data.yaml"
        if forecast_source == "kaggle":
            dl.download_kaggle(cfg)
    data_yaml = data_yaml or resolve_path(cfg["datasets"]["vision"]["target_dir"]) / "data.yaml"
    if "audit" in stages:
        write_reports(audit_dataset(data_yaml, cfg), resolve_path(cfg["paths"]["reports_dir"]))
    if "train" in stages:
        from src.vision.train import run as train_run

        train_run(cfg, data_yaml, {})
    if "infer" in stages:
        if source is None:
            raise ValueError("--source is required for the infer stage")
        from src.vision.infer import run_inference

        run_inference(cfg, source, out_root / "inference")
    if "kpi" in stages:
        logs = pd.read_parquet(logs_path)
        engine = KPIEngine(cfg["kpi"])
        _write_json(engine.compute(logs).to_dict(), out_root / "kpi_summary.json")
        engine.per_unit(logs).to_csv(out_root / "kpi_per_unit.csv", index=False)
        engine.daily(logs).to_csv(out_root / "daily_workload.csv", index=False)
    if "forecast" in stages:
        if forecast_source == "kaggle":
            from src.data.timeseries import kaggle_forecast_config, load_kaggle_daily_series

            fcfg = kaggle_forecast_config(cfg)
            run_forecasting(load_kaggle_daily_series(fcfg), fcfg, tag="")
        else:
            run_forecasting(pd.read_csv(out_root / "daily_workload.csv"), cfg, tag="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YardVision KPI pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--sample-check", action="store_true", help="End-to-end run on SYNTHETIC data")
    parser.add_argument("--skip-vision", action="store_true", help="With --sample-check: skip YOLO train/infer")
    parser.add_argument("--stages", default="audit,infer,kpi,forecast",
                        help=f"Comma list from {','.join(ALL_STAGES)}")
    parser.add_argument("--source", help="Image/video file or folder for inference")
    parser.add_argument("--data", help="data.yaml (default: datasets.vision.target_dir/data.yaml)")
    parser.add_argument("--forecast-source", choices=["detections", "kaggle"], default="detections")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_from_config(cfg)
    try:
        if args.sample_check:
            sample_check(cfg, skip_vision=args.skip_vision)
            return 0
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        bad = [s for s in stages if s not in ALL_STAGES]
        if bad:
            parser.error(f"Unknown stages: {bad}")
        return run_stages(cfg, stages, Path(args.source) if args.source else None, args.forecast_source,
                          Path(args.data) if args.data else None)
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
