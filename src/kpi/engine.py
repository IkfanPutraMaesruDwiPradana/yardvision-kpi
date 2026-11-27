"""Logistics KPI engine for container damage inspection.

KPIs (all computed from ``detection_logs`` + ``kpi`` section of config):

* ``damage_rate_pct``: % of inspected units (container image / video frame)
  with at least one damage detection above ``min_confidence``.
* ``severity_index``: sum of severity weights of all detections divided by
  the number of inspected units (average weighted damage load per unit).
  ``severity_index_norm`` rescales it to 0-100 relative to one high-severity
  finding per unit.
* ``estimated_repair_cost_usd``: sum of per-finding repair cost by severity.
* ``estimated_downtime_hours``: (sum of per-finding repair hours + inspection
  overhead per damaged unit) / parallel crews.

Cost/hour parameters are business ASSUMPTIONS from config, not measured data.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("unit_id", "class_name", "confidence")


class KPIError(ValueError):
    """Raised when inputs to the KPI engine are invalid."""


@dataclass
class KPIResult:
    n_units: int
    n_damaged_units: int
    n_detections: int
    damage_rate_pct: float
    severity_index: float
    severity_index_norm: float
    estimated_repair_cost_usd: float
    estimated_labor_hours: float
    estimated_downtime_hours: float
    detections_by_severity: dict[str, int]
    detections_by_class: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KPIEngine:
    """Compute damage KPIs from detection logs using config parameters."""

    def __init__(self, kpi_cfg: dict[str, Any]) -> None:
        try:
            self.weights: dict[str, float] = {k: float(v) for k, v in kpi_cfg["severity_weights"].items()}
            self.cost: dict[str, float] = {k: float(v) for k, v in kpi_cfg["repair_cost_usd"].items()}
            self.hours: dict[str, float] = {k: float(v) for k, v in kpi_cfg["repair_hours"].items()}
        except (KeyError, TypeError, ValueError) as exc:
            raise KPIError(f"Invalid kpi config: {exc}") from exc
        self.class_severity: dict[str, str] = {str(k).lower(): str(v) for k, v in
                                               (kpi_cfg.get("class_severity") or {}).items()}
        self.default_severity: str = str(kpi_cfg.get("default_severity", "medium"))
        self.overhead: float = float(kpi_cfg.get("inspection_overhead_hours", 0.0))
        self.crews: int = max(1, int(kpi_cfg.get("parallel_crews", 1)))
        self.min_conf: float = float(kpi_cfg.get("min_confidence", 0.0))
        for level in set(self.class_severity.values()) | {self.default_severity}:
            for name, table in (("severity_weights", self.weights), ("repair_cost_usd", self.cost),
                                ("repair_hours", self.hours)):
                if level not in table:
                    raise KPIError(f"Severity level '{level}' missing from kpi.{name}")
        self._warned: set[str] = set()

    def severity_of(self, class_name: str) -> str:
        """Map a detector class name to a severity level (case-insensitive)."""
        key = str(class_name).lower()
        if key in self.class_severity:
            return self.class_severity[key]
        for token, level in self.class_severity.items():  # substring fallback, e.g. "major dent"
            if token in key:
                return level
        if key not in self._warned:
            logger.warning("Class '%s' not mapped in kpi.class_severity; using '%s'", class_name,
                           self.default_severity)
            self._warned.add(key)
        return self.default_severity

    def enrich(self, logs: pd.DataFrame) -> pd.DataFrame:
        """Add severity/weight/cost/hours columns to valid detection rows."""
        missing = [c for c in REQUIRED_COLUMNS if c not in logs.columns]
        if missing:
            raise KPIError(f"detection logs missing columns: {missing}")
        df = logs.copy()
        conf = pd.to_numeric(df["confidence"], errors="coerce")
        df["is_detection"] = df["class_name"].notna() & (conf >= self.min_conf)
        sev = df["class_name"].where(df["is_detection"]).map(
            lambda c: self.severity_of(c) if isinstance(c, str) else None)
        df["severity"] = sev
        df["severity_weight"] = sev.map(self.weights).fillna(0.0).astype(float)
        df["repair_cost_usd"] = sev.map(self.cost).fillna(0.0).astype(float)
        df["repair_hours"] = sev.map(self.hours).fillna(0.0).astype(float)
        return df

    def compute(self, logs: pd.DataFrame) -> KPIResult:
        """Compute aggregate KPIs over all rows of ``logs``."""
        if logs is None or len(logs) == 0:
            return KPIResult(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {})
        df = self.enrich(logs)
        n_units = int(df["unit_id"].nunique())
        det = df[df["is_detection"]]
        damaged = int(det["unit_id"].nunique())
        weight_sum = float(det["severity_weight"].sum())
        labor = float(det["repair_hours"].sum()) + self.overhead * damaged
        sev_index = weight_sum / n_units if n_units else 0.0
        max_w = max(self.weights.values()) if self.weights else 1.0
        return KPIResult(
            n_units=n_units,
            n_damaged_units=damaged,
            n_detections=int(len(det)),
            damage_rate_pct=round(100.0 * damaged / n_units, 4) if n_units else 0.0,
            severity_index=round(sev_index, 4),
            severity_index_norm=round(min(100.0, 100.0 * sev_index / max_w), 4),
            estimated_repair_cost_usd=round(float(det["repair_cost_usd"].sum()), 2),
            estimated_labor_hours=round(labor, 3),
            estimated_downtime_hours=round(labor / self.crews, 3),
            detections_by_severity={str(k): int(v) for k, v in det["severity"].value_counts().items()},
            detections_by_class={str(k): int(v) for k, v in det["class_name"].value_counts().items()},
        )

    def per_unit(self, logs: pd.DataFrame) -> pd.DataFrame:
        """One row per inspected unit with its damage load, cost and repair hours."""
        df = self.enrich(logs)
        grp = df.groupby("unit_id", sort=True)
        out = pd.DataFrame({
            "source": grp["source"].first() if "source" in df.columns else None,
            "n_detections": grp["is_detection"].sum().astype(int),
            "severity_score": grp["severity_weight"].sum(),
            "repair_cost_usd": grp["repair_cost_usd"].sum(),
            "repair_hours": grp["repair_hours"].sum(),
        }).reset_index()
        out["is_damaged"] = out["n_detections"] > 0
        out["repair_hours"] += out["is_damaged"] * self.overhead
        return out

    def daily(self, logs: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
        """Daily KPI series (input for maintenance-workload forecasting)."""
        if time_col not in logs.columns:
            raise KPIError(f"Column '{time_col}' required for daily aggregation")
        df = self.enrich(logs)
        df["date"] = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.tz_localize(None).dt.floor("D")
        df = df.dropna(subset=["date"])
        rows = []
        for day, g in df.groupby("date"):
            r = self.compute(g)
            rows.append({"date": day, "n_units": r.n_units, "damaged_units": r.n_damaged_units,
                         "damage_rate_pct": r.damage_rate_pct, "severity_index": r.severity_index,
                         "repair_cost_usd": r.estimated_repair_cost_usd,
                         "maintenance_hours": r.estimated_labor_hours})
        return pd.DataFrame(rows)


def compute_kpis(logs: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper returning KPIs as a dict."""
    return KPIEngine(cfg["kpi"]).compute(logs).to_dict()
