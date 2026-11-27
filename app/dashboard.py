"""YardVision KPI - Streamlit dashboard.

Run::

    streamlit run app/dashboard.py

Upload container photos/videos -> ONNX detection -> KPI cards -> 14-day
maintenance forecast with confidence interval -> CSV export.
"""
from __future__ import annotations

import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kpi.engine import KPIEngine  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.vision.infer import (IMAGE_EXTS, LOG_COLUMNS, VIDEO_EXTS, InferenceError,  # noqa: E402
                              OnnxYoloDetector, _rows, annotate, infer_video)

logger = logging.getLogger("dashboard")
st.set_page_config(page_title="YardVision KPI", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner=False)
def get_config() -> dict[str, Any]:
    return load_config()


def candidate_models(cfg: dict[str, Any]) -> list[Path]:
    """Real model first, then the SYNTHETIC sample-check model, then any other .onnx."""
    paths = [resolve_path(cfg["paths"]["onnx_model"]),
             resolve_path(cfg["paths"]["models_dir"]) / "sample_check_synthetic.onnx"]
    paths += sorted(resolve_path(cfg["paths"]["models_dir"]).glob("*.onnx"))
    seen: list[Path] = []
    for p in paths:
        if p.is_file() and p not in seen:
            seen.append(p)
    return seen


@st.cache_resource(show_spinner=False)
def get_detector(model_path: str, conf: float, iou: float, names: tuple[str, ...]) -> OnnxYoloDetector:
    return OnnxYoloDetector(model_path, list(names), conf, iou)


def find_forecast(cfg: dict[str, Any]) -> tuple[Path | None, bool]:
    """Return (forecast_dir, is_synthetic). Real outputs win over sample-check outputs."""
    out = resolve_path(cfg["paths"]["outputs_dir"])
    real, sample = out / "forecast", out / "sample_check" / "forecast"
    if any(real.glob("forecast_[0-9]*d*.csv")):
        return real, False
    if any(sample.glob("forecast_[0-9]*d*.csv")):
        return sample, True
    return None, False


def forecast_chart(history: pd.DataFrame, fc: pd.DataFrame, target: str, ci: float) -> go.Figure:
    hist = history.tail(90)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist[target], name="Histori", mode="lines",
                             line=dict(color="#4C78A8")))
    fig.add_trace(go.Scatter(x=pd.concat([fc["date"], fc["date"][::-1]]),
                             y=pd.concat([fc["yhat_upper"], fc["yhat_lower"][::-1]]),
                             fill="toself", fillcolor="rgba(245,133,24,0.2)", line=dict(width=0),
                             name=f"CI {int(ci * 100)}%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["yhat"], name=f"Forecast ({fc['best_model'].iloc[0]})",
                             mode="lines+markers", line=dict(color="#F58518")))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      yaxis_title=target, legend=dict(orientation="h", y=1.1))
    return fig


def run_uploads(files: list[Any], detector: OnnxYoloDetector, cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[tuple[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    previews: list[tuple[str, np.ndarray]] = []
    icfg = cfg["vision"]["infer"]
    ts = pd.Timestamp.now(tz="UTC").isoformat()
    for up in files:
        ext = Path(up.name).suffix.lower()
        data = up.getvalue()
        if ext in IMAGE_EXTS:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.warning(f"Gambar tidak terbaca: {up.name}")
                continue
            dets = detector.predict(img)
            rows += _rows(up.name, Path(up.name).stem, 0, ts, dets)
            previews.append((up.name, cv2.cvtColor(annotate(img, dets), cv2.COLOR_BGR2RGB)))
        elif ext in VIDEO_EXTS:
            with tempfile.TemporaryDirectory() as tmp:
                vpath = Path(tmp) / up.name
                vpath.write_bytes(data)
                rows += infer_video(detector, vpath, Path(tmp) / "out", int(icfg.get("video_frame_stride", 5)),
                                    int(icfg.get("max_video_frames", 600)))
                cap = cv2.VideoCapture(str(Path(tmp) / "out" / f"{vpath.stem}_annotated.mp4"))
                ok, frame = cap.read()
                cap.release()
                if ok:
                    previews.append((f"{up.name} (frame pertama teranotasi)", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        else:
            st.warning(f"Format tidak didukung: {up.name}")
    return pd.DataFrame(rows, columns=LOG_COLUMNS), previews


def main() -> None:
    cfg = get_config()
    st.title("📦 YardVision KPI")
    st.caption("Container Damage Inspection & Maintenance Workload Forecasting")

    with st.sidebar:
        st.header("Pengaturan")
        models = candidate_models(cfg)
        model_path = st.selectbox("Model ONNX", models, format_func=lambda p: p.name) if models else None
        conf = st.slider("Confidence threshold", 0.01, 0.95, float(cfg["vision"]["infer"]["conf_threshold"]), 0.01)
        iou = st.slider("IoU NMS", 0.1, 0.9, float(cfg["vision"]["infer"]["iou_threshold"]), 0.05)
        st.markdown("Tarif biaya/jam di KPI adalah **asumsi** dari `configs/config.yaml`.")

    if model_path is not None and "synthetic" in model_path.name:
        st.warning("Model yang dipilih adalah model **SINTETIS** dari `--sample-check` (1 epoch). "
                   "Hasil deteksi tidak bermakna. Latih model riil di Colab lalu taruh di "
                   f"`{cfg['paths']['onnx_model']}`.")

    tab_det, tab_fc = st.tabs(["🔍 Deteksi & KPI", "📈 Forecast Workload"])
    engine = KPIEngine(cfg["kpi"])

    with tab_det:
        files = st.file_uploader("Unggah foto/video kontainer", accept_multiple_files=True,
                                 type=[e.strip(".") for e in sorted(IMAGE_EXTS | VIDEO_EXTS)])
        if model_path is None:
            st.error("Belum ada model ONNX di folder `models/`. Jalankan `python -m src.pipeline --sample-check` "
                     "atau export model dari notebook Colab.")
        elif files:
            try:
                detector = get_detector(str(model_path), conf, iou, tuple(cfg["vision"]["class_names"]))
                with st.spinner("Menjalankan deteksi ONNX (CPU)..."):
                    logs, previews = run_uploads(files, detector, cfg)
            except InferenceError as exc:
                st.error(str(exc))
                logs, previews = pd.DataFrame(columns=LOG_COLUMNS), []
            if not logs.empty:
                k = engine.compute(logs)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Damage rate", f"{k.damage_rate_pct:.1f}%", help=f"{k.n_damaged_units}/{k.n_units} unit")
                c2.metric("Severity index", f"{k.severity_index:.2f}", help=f"Normalized: {k.severity_index_norm:.1f}/100")
                c3.metric("Est. repair cost", f"${k.estimated_repair_cost_usd:,.0f}")
                c4.metric("Est. downtime", f"{k.estimated_downtime_hours:.1f} jam")
                if k.detections_by_class:
                    st.bar_chart(pd.Series(k.detections_by_class, name="deteksi"))
                cols = st.columns(3)
                for i, (name, img) in enumerate(previews[:9]):
                    cols[i % 3].image(img, caption=name, use_container_width=True)
                per_unit = engine.per_unit(logs)
                st.dataframe(per_unit, use_container_width=True, hide_index=True)
                d1, d2 = st.columns(2)
                d1.download_button("⬇️ Export detection logs (CSV)", logs.to_csv(index=False).encode("utf-8"),
                                   "detection_logs.csv", "text/csv")
                d2.download_button("⬇️ Export KPI per unit (CSV)", per_unit.to_csv(index=False).encode("utf-8"),
                                   "kpi_per_unit.csv", "text/csv")
        else:
            st.info("Unggah satu atau lebih gambar/video untuk memulai.")

    with tab_fc:
        fdir, synthetic = find_forecast(cfg)
        if fdir is None:
            st.info("Belum ada hasil forecast. Jalankan `python -m src.pipeline --sample-check` "
                    "atau `python -m src.forecasting.forecaster --source kaggle`.")
            return
        if synthetic:
            st.warning("Menampilkan forecast dari series **SINTETIS** (`--sample-check`). Bukan data riil.")
        fc_file = sorted(fdir.glob("forecast_[0-9]*d*.csv"))[-1]
        match = re.match(r"forecast_\d+d(.*)$", fc_file.stem)
        sfx = match.group(1) if match else ""
        fc = pd.read_csv(fc_file, parse_dates=["date"])
        hist_file = fdir / f"history{sfx}.csv"
        history = pd.read_csv(hist_file, parse_dates=["date"]) if hist_file.is_file() else pd.DataFrame()
        summ_file = fdir / f"forecast_summary{sfx}.json"
        summary = json.loads(summ_file.read_text(encoding="utf-8")) if summ_file.is_file() else {}
        target = summary.get("target", cfg["forecasting"]["target"])
        if not history.empty:
            st.plotly_chart(forecast_chart(history, fc, target, float(summary.get("ci_level", 0.8))),
                            use_container_width=True)
        if summary.get("comparison"):
            st.subheader(f"Walk-forward CV ({summary.get('n_folds')} fold × {summary.get('horizon')} hari)")
            st.dataframe(pd.DataFrame(summary["comparison"]), hide_index=True, use_container_width=True)
        st.dataframe(fc, hide_index=True, use_container_width=True)
        st.download_button("⬇️ Export forecast (CSV)", fc.to_csv(index=False).encode("utf-8"),
                           fc_file.name, "text/csv")


main()
