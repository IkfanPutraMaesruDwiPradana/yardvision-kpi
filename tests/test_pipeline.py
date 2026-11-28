"""End-to-end tests for audit, KPI engine, forecaster (+ ONNX decoder smoke test).

All test data is SYNTHETIC and generated on the fly.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.audit_dataset import audit_dataset, write_reports
from src.data.synthetic import make_synthetic_workload_series, make_synthetic_yolo_dataset
from src.data.timeseries import SeriesError, to_daily
from src.forecasting.features import feature_columns, make_features, training_matrix, validate_series
from src.forecasting.forecaster import (ForecastError, mape, moving_average, run_forecasting,
                                        seasonal_naive, walk_forward)
from src.kpi.engine import KPIEngine, KPIError
from src.utils.config import ConfigError, load_config

NAMES = ["DAMAGE - DEFRAME", "DAMAGE - HOLE", "DAMAGE - MAJOR DENT", "DAMAGE - MINOR DENT", "DAMAGE - RUST"]


# ----------------------------------------------------------------- config
def test_config_loads_required_sections() -> None:
    cfg = load_config(load_env=False)
    for key in ("paths", "vision", "kpi", "forecasting", "datasets"):
        assert key in cfg
    assert cfg["vision"]["class_names"] == NAMES
    assert set(cfg["kpi"]["class_severity"].values()) <= set(cfg["kpi"]["severity_weights"])


def test_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


# ----------------------------------------------------------------- audit
def test_audit_clean_synthetic_dataset(cfg: dict[str, Any], tmp_path: Path) -> None:
    data_yaml = make_synthetic_yolo_dataset(tmp_path / "ds", NAMES, n_train=15, n_val=5, seed=1)
    report = audit_dataset(data_yaml, cfg)
    assert report["is_synthetic"] is True
    assert report["total_images"] == 20
    assert report["blocking_issue_count"] == 0
    assert report["class_names_match_config"] is True
    jpath, mpath = write_reports(report, tmp_path / "rep")
    assert json.loads(jpath.read_text())["total_images"] == 20
    assert "Dataset Audit Report" in mpath.read_text()


def test_audit_detects_corrupt_and_invalid_labels(cfg: dict[str, Any], tmp_path: Path) -> None:
    data_yaml = make_synthetic_yolo_dataset(tmp_path / "ds", NAMES, n_train=6, n_val=2, seed=2)
    img_dir, lbl_dir = tmp_path / "ds" / "train" / "images", tmp_path / "ds" / "train" / "labels"
    (img_dir / "broken.jpg").write_bytes(b"not an image")
    (img_dir / "nolabel.jpg").write_bytes((img_dir / "synthetic_train_0000.jpg").read_bytes())
    (img_dir / "bad.jpg").write_bytes((img_dir / "synthetic_train_0000.jpg").read_bytes())
    (lbl_dir / "bad.txt").write_text("9 0.5 0.5 0.1 0.1\n0 1.2 0.5 0.3 0.3\n1 0.5 0.5 0.1\n0 0.5 0.5 0.001 0.001\n")
    (lbl_dir / "orphan.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    report = audit_dataset(data_yaml, cfg)
    train = next(s for s in report["splits"] if s["split"] == "train")
    assert len(train["corrupt_images"]) == 1
    assert train["missing_labels"] == ["nolabel.jpg"]
    assert train["orphan_labels"] == ["orphan.txt"]
    assert len(train["invalid_class_rows"]) == 1
    assert len(train["out_of_bounds_boxes"]) == 1
    assert len(train["malformed_rows"]) == 1
    assert len(train["tiny_boxes"]) == 1
    assert report["passed"] is False


# ----------------------------------------------------------------- KPI
@pytest.fixture()
def logs() -> pd.DataFrame:
    """4 units: u1 hole+rust, u2 minor dent, u3/u4 clean; one low-conf row ignored."""
    return pd.DataFrame([
        {"unit_id": "u1", "source": "a.jpg", "class_name": "DAMAGE - HOLE", "confidence": 0.9, "timestamp": "2025-01-01T08:00:00Z"},
        {"unit_id": "u1", "source": "a.jpg", "class_name": "DAMAGE - RUST", "confidence": 0.6, "timestamp": "2025-01-01T08:00:00Z"},
        {"unit_id": "u2", "source": "b.jpg", "class_name": "DAMAGE - MINOR DENT", "confidence": 0.7, "timestamp": "2025-01-01T09:00:00Z"},
        {"unit_id": "u3", "source": "c.jpg", "class_name": None, "confidence": None, "timestamp": "2025-01-02T09:00:00Z"},
        {"unit_id": "u4", "source": "d.jpg", "class_name": "DAMAGE - HOLE", "confidence": 0.1, "timestamp": "2025-01-02T10:00:00Z"},
    ])


def test_kpi_values_match_hand_calculation(cfg: dict[str, Any], logs: pd.DataFrame) -> None:
    k = cfg["kpi"]
    res = KPIEngine(k).compute(logs)
    assert res.n_units == 4
    assert res.n_damaged_units == 2
    assert res.n_detections == 3
    assert res.damage_rate_pct == pytest.approx(50.0)
    w = k["severity_weights"]
    assert res.severity_index == pytest.approx((w["high"] + w["low"] + w["medium"]) / 4)
    c = k["repair_cost_usd"]
    assert res.estimated_repair_cost_usd == pytest.approx(c["high"] + c["low"] + c["medium"])
    h = k["repair_hours"]
    labor = h["high"] + h["low"] + h["medium"] + 2 * k["inspection_overhead_hours"]
    assert res.estimated_labor_hours == pytest.approx(labor)
    assert res.estimated_downtime_hours == pytest.approx(labor / k["parallel_crews"])
    assert res.detections_by_severity == {"high": 1, "low": 1, "medium": 1}


def test_kpi_per_unit_and_daily(cfg: dict[str, Any], logs: pd.DataFrame) -> None:
    eng = KPIEngine(cfg["kpi"])
    pu = eng.per_unit(logs).set_index("unit_id")
    assert bool(pu.loc["u1", "is_damaged"]) and not bool(pu.loc["u4", "is_damaged"])
    daily = eng.daily(logs)
    assert list(daily["n_units"]) == [2, 2]
    assert list(daily["damaged_units"]) == [2, 0]


def test_kpi_empty_and_unknown_class(cfg: dict[str, Any]) -> None:
    eng = KPIEngine(cfg["kpi"])
    assert eng.compute(pd.DataFrame()).damage_rate_pct == 0.0
    assert eng.severity_of("crack on door") == "high"  # substring fallback
    assert eng.severity_of("graffiti") == cfg["kpi"]["default_severity"]


def test_kpi_invalid_config_raises(cfg: dict[str, Any]) -> None:
    bad = {**cfg["kpi"], "repair_cost_usd": {"high": 1.0}}
    with pytest.raises(KPIError):
        KPIEngine(bad)
    with pytest.raises(KPIError):
        KPIEngine(cfg["kpi"]).compute(pd.DataFrame({"foo": [1]}))


# ----------------------------------------------------------------- features
def test_features_have_no_lookahead() -> None:
    s = make_synthetic_workload_series(60, target="y")
    feats = make_features(s, "y", [1, 7], [7])
    assert feats.loc[10, "lag_1"] == s.loc[9, "y"]
    assert feats.loc[10, "roll_mean_7"] == pytest.approx(s.loc[3:9, "y"].mean())
    X, y = training_matrix(s, "y", [1, 7], [7])
    assert list(X.columns) == feature_columns([1, 7], [7])
    assert len(X) == len(y) and X.notna().all().all()


def test_validate_series_fills_gaps() -> None:
    df = pd.DataFrame({"date": ["2025-01-01", "2025-01-03", "2025-01-03"], "y": [1.0, 3.0, 1.0]})
    out = validate_series(df, "y")
    assert len(out) == 3 and out["y"].tolist() == [1.0, 2.5, 4.0]


def test_to_daily_aggregates_and_errors() -> None:
    df = pd.DataFrame({"ts": ["2025-01-01 08:00", "2025-01-01 12:00", "2025-01-03"], "v": [1, 2, 5]})
    out = to_daily(df, "ts", "v")
    assert out["v"].tolist() == [3.0, 0.0, 5.0]
    with pytest.raises(SeriesError):
        to_daily(df, "missing", "v")


# ----------------------------------------------------------------- forecaster
def test_baselines() -> None:
    hist = np.arange(14, dtype=float)
    assert seasonal_naive(hist, 9, 7).tolist() == [7, 8, 9, 10, 11, 12, 13, 7, 8]
    assert moving_average(hist, 3, 7).tolist() == [10.0, 10.0, 10.0]
    assert np.isnan(mape(np.zeros(3), np.ones(3)))


def test_walk_forward_and_forecast_outputs(cfg: dict[str, Any], tmp_path: Path) -> None:
    series = make_synthetic_workload_series(200, target=cfg["forecasting"]["target"])
    folds, preds = walk_forward(validate_series(series, cfg["forecasting"]["target"]), cfg["forecasting"],
                                cfg["forecasting"]["target"])
    assert set(folds["model"]) == {"lightgbm", "seasonal_naive", "moving_average"}
    assert folds["fold"].nunique() == 2
    assert np.isfinite(folds[["MAE", "RMSE"]].to_numpy()).all()

    res = run_forecasting(series, cfg, out_dir=tmp_path / "fc", model_dir=tmp_path / "m", tag="synthetic")
    fc = pd.read_csv(tmp_path / "fc" / "forecast_14d_synthetic.csv")
    assert len(fc) == 14
    assert (fc["yhat_lower"] <= fc["yhat"] + 1e-9).all() and (fc["yhat"] <= fc["yhat_upper"] + 1e-9).all()
    assert (tmp_path / "m" / "lgbm_forecaster_synthetic.joblib").is_file()
    assert res["best_model"] in {"lightgbm", "seasonal_naive", "moving_average"}
    # On a strongly weekly-seasonal series the seasonal-aware models must beat the flat moving average.
    comp = {r["model"]: r["MAE"] for r in res["comparison"]}
    assert min(comp["lightgbm"], comp["seasonal_naive"]) < comp["moving_average"]


def test_forecast_too_short_series_raises(cfg: dict[str, Any]) -> None:
    short = make_synthetic_workload_series(30, target=cfg["forecasting"]["target"])
    with pytest.raises(ForecastError):
        walk_forward(short, cfg["forecasting"], cfg["forecasting"]["target"])


# ----------------------------------------------------------------- vision (ONNX decoder)
def test_onnx_missing_model_error(cfg: dict[str, Any]) -> None:
    from src.vision.infer import InferenceError, OnnxYoloDetector

    with pytest.raises(InferenceError):
        OnnxYoloDetector(cfg["paths"]["onnx_model"])


def test_onnx_decoder_on_handmade_model(tmp_path: Path) -> None:
    """Build a tiny ONNX graph that emits a fixed YOLOv8-shaped output and check decoding + NMS."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from src.vision.infer import OnnxYoloDetector, run_inference

    n_cls, n_anchor, size = 2, 3, 64
    out = np.zeros((1, 4 + n_cls, n_anchor), dtype=np.float32)
    out[0, :4, 0] = [32, 32, 20, 20]; out[0, 4, 0] = 0.9   # class 0, strong
    out[0, :4, 1] = [33, 33, 20, 20]; out[0, 4, 1] = 0.8   # overlapping duplicate -> suppressed by NMS
    out[0, :4, 2] = [10, 10, 8, 8];   out[0, 5, 2] = 0.1   # below threshold
    const = numpy_helper.from_array(out, "const_out")
    zero = numpy_helper.from_array(np.zeros((1,), np.float32), "zero")
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
         helper.make_node("Mul", ["s", "zero"], ["z"]),
         helper.make_node("Add", ["const_out", "z"], ["output0"])],
        "fake_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + n_cls, n_anchor])],
        initializer=[const, zero],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 7
    meta = model.metadata_props.add()
    meta.key, meta.value = "names", "{0: 'DAMAGE - HOLE', 1: 'DAMAGE - RUST'}"
    path = tmp_path / "fake.onnx"
    onnx.save(model, path)

    det = OnnxYoloDetector(path, conf_threshold=0.25, iou_threshold=0.45)
    assert det.imgsz == size and det.class_names == ["DAMAGE - HOLE", "DAMAGE - RUST"]
    img = np.full((size, size, 3), 127, np.uint8)
    dets = det.predict(img)
    assert len(dets) == 1 and dets[0].class_name == "DAMAGE - HOLE"
    assert dets[0].box == pytest.approx((22.0, 22.0, 42.0, 42.0), abs=1.0)

    import cv2
    media = tmp_path / "media"
    media.mkdir()
    cv2.imwrite(str(media / "unit1.jpg"), img)
    cfg = load_config(load_env=False)
    logs = run_inference(cfg, media, tmp_path / "annot", path, tmp_path / "logs.parquet")
    assert (tmp_path / "logs.parquet").is_file() and (tmp_path / "annot" / "unit1_annotated.jpg").is_file()
    assert KPIEngine(cfg["kpi"]).compute(logs).damage_rate_pct == 100.0


# ----------------------------------------------------------------- Kaggle-shaped loader (synthetic CSV)
def test_kaggle_loader_and_forecast_stage(cfg: dict[str, Any], tmp_path: Path) -> None:
    """Mimics the PortWatch CSV layout (one row per port per day) with SYNTHETIC values."""
    from src.data.timeseries import kaggle_forecast_config, load_kaggle_daily_series
    from src.pipeline import run_stages

    days = pd.date_range("2023-01-01", periods=150, freq="D")
    rng = np.random.default_rng(0)
    rows = []
    for pid, name, level in (("port514", "Tanjung Priok", 12), ("port0", "Abbot Point", 0)):
        for d in days:
            rows.append({"date": d.strftime("%Y/%m/%d 00:00:00+00"), "portid": pid, "portname": name,
                         "portcalls_container": int(level + 3 * (d.dayofweek < 5) + rng.integers(0, 3)),
                         "ObjectId": len(rows)})
    folder = tmp_path / "port_activity"
    folder.mkdir()
    pd.DataFrame(rows).to_csv(folder / "Daily_Port_Activity_Data_and_Trade_Estimates.csv", index=False)
    cfg["datasets"]["timeseries"]["target_dir"] = str(folder)

    fcfg = kaggle_forecast_config(cfg)
    assert fcfg["forecasting"]["target"] == "portcalls_container"
    series = load_kaggle_daily_series(fcfg)
    assert len(series) == 150 and list(series.columns) == ["date", "portcalls_container"]
    assert series["portcalls_container"].min() >= 12  # Abbot Point rows filtered out

    assert run_stages(cfg, ["forecast"], None, "kaggle", None) == 0
    summary = json.loads((tmp_path / "outputs" / "forecast" / "forecast_summary.json").read_text())
    assert summary["target"] == "portcalls_container" and summary["horizon"] == 14


# ----------------------------------------------------------------- dataset preparation (Roboflow layouts)
def _roboflow_layout(root: Path, splits: tuple[str, ...]) -> Path:
    src = root / "_src"
    make_synthetic_yolo_dataset(src, NAMES, n_train=20, n_val=6, seed=3)
    ds = root / "ds"
    for split in splits:
        shutil.copytree(src / ("valid" if split != "train" else "train"), ds / split)
    lines = ["train: ../train/images", "val: ../valid/images", "test: ../test/images", "nc: 5", f"names: {NAMES}"]
    (ds / "data.yaml").write_text("\n".join(lines), encoding="utf-8")
    return ds / "data.yaml"


@pytest.mark.parametrize("splits,expected_val", [
    (("train", "valid", "test"), "valid"),
    (("train", "test"), "test"),
    (("train",), "valid_auto"),
])
def test_prepare_data_yaml_handles_roboflow_layouts(tmp_path: Path, splits: tuple[str, ...], expected_val: str) -> None:
    import yaml

    from src.data.prepare_dataset import prepare_data_yaml

    data_yaml = _roboflow_layout(tmp_path, splits)
    out = prepare_data_yaml(data_yaml)
    meta = yaml.safe_load(out.read_text())
    assert Path(meta["train"]).is_dir() and Path(meta["val"]).is_dir()
    assert Path(meta["val"]).parent.name == expected_val
    if expected_val == "valid_auto":
        n_train = len(list(Path(meta["train"]).glob("*.jpg")))
        n_val = len(list(Path(meta["val"]).glob("*.jpg")))
        assert n_train + n_val == 20 and n_val == 3  # 15% moved, no overlap
        assert prepare_data_yaml(data_yaml) == out  # idempotent: re-uses valid_auto
        assert len(list(Path(meta["train"]).glob("*.jpg"))) == n_train


def test_split_overlap_report_flags_duplicates(tmp_path: Path) -> None:
    from src.data.prepare_dataset import prepare_data_yaml

    data_yaml = _roboflow_layout(tmp_path, ("train", "valid"))
    ds = data_yaml.parent
    first = sorted((ds / "train" / "images").glob("*.jpg"))[0]
    shutil.copy(first, ds / "valid" / "images" / "leak.jpg")
    prepare_data_yaml(data_yaml)
    report = json.loads((ds / "split_report.json").read_text())
    assert report["exact_duplicates"]["train-val"] == 1
    assert report["n_images"]["train"] == 20 and report["val_source"] == "valid"
