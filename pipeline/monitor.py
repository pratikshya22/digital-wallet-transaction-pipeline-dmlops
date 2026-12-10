"""
monitor.py — Ongoing Data & Model Drift Monitoring (Evidently AI)
=================================================================
DESIGN RATIONALE
  Monitoring is **NOT** a task inside the training DAG. It is a
  lifecycle-spanning activity that runs independently and continuously across
  the full system lifetime — not just after a training run. It therefore lives
  outside Airflow entirely and is executed either:
    • on-demand  :  python -m pipeline.monitor
    • continuously: python -m pipeline.monitor --loop --interval 300
                    (used by the dedicated `monitor` service in docker-compose)

DATA SOURCES (apples-to-apples — both RAW, un-transformed)
  Reference → MODEL_DIR/reference_data.parquet   (raw training features + target,
              written by preprocessing.py)
  Current   → MariaDB ColumnStore (columnar warehouse) recent fact_transaction
              rows joined back to their dimensions

OUTPUTS
  REPORTS_DIR/data_drift_report.html    — Evidently drift visualisation
  REPORTS_DIR/data_quality_report.html  — Evidently data-quality report
  REPORTS_DIR/monitoring_result.json    — machine-readable summary (drift flag)
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text

from pipeline.config import (
    CATEGORICAL_FEATURES,
    MARIADB_URI,
    MODEL_DIR,
    NUMERICAL_FEATURES,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEMPORAL_FEATURES,
)

logger = logging.getLogger(__name__)

DRIFT_SHARE_THRESHOLD = 0.30


# ── Type coercion ────────────────────────────────────────────────────
def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Align dtypes so Evidently compares like with like.

    MariaDB DECIMAL columns come back from SQLAlchemy as Python ``Decimal``
    objects (dtype ``object``), whereas the reference parquet stores them as
    ``float64``.  That mismatch makes Evidently raise
    ``'float' object has no attribute 'shape'``.  We force numeric/temporal
    columns to float64 and categorical/target columns to str.
    """
    for col in NUMERICAL_FEATURES + TEMPORAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


# ── Data loaders ─────────────────────────────────────────────────────
def _load_reference() -> pd.DataFrame:
    ref_path = MODEL_DIR / "reference_data.parquet"
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference data not found at {ref_path}. "
            "Run the training pipeline (validate → etl → preprocess → train) first."
        )
    df = pq.read_table(str(ref_path)).to_pandas()
    logger.info("Reference baseline loaded: %d rows", len(df))
    return df


def _load_current_from_warehouse(limit: int = 1000) -> pd.DataFrame:
    """Load recent transactions from the MariaDB ColumnStore warehouse."""
    engine = create_engine(MARIADB_URI)
    query = text(
        """
        SELECT f.product_amount, f.transaction_fee, f.cashback, f.loyalty_points,
               f.payment_method, f.transaction_status,
               u.device_type, u.location,
               p.product_category,
               d.day_of_week, d.month, d.quarter
        FROM fact_transaction f
        JOIN dim_user     u ON f.user_id     = u.user_id
        JOIN dim_product  p ON f.product_id  = p.product_id
        JOIN dim_date     d ON f.date_id     = d.date_id
        LIMIT :lim
        """
    )
    try:
        with engine.connect() as conn:
            rows = conn.execute(query, {"lim": limit})
            df = pd.DataFrame(rows.fetchall(), columns=rows.keys())
        logger.info("Current data loaded from ColumnStore warehouse: %d rows", len(df))
    finally:
        engine.dispose()
    return df


# ── Main monitoring routine ──────────────────────────────────────────
def run_monitoring() -> dict:
    logger.info("═══ MONITORING START — %s ═══", datetime.now().isoformat())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_df = _load_reference()
    curr_df = _load_current_from_warehouse()
    if curr_df.empty:
        logger.warning("No current data — skipping this monitoring cycle.")
        return {"drift_detected": False, "reason": "no_current_data"}

    raw_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + TEMPORAL_FEATURES
    shared = [c for c in raw_cols if c in ref_df.columns and c in curr_df.columns]
    if TARGET_COLUMN in ref_df.columns and TARGET_COLUMN in curr_df.columns:
        shared.append(TARGET_COLUMN)

    ref_subset = _coerce_types(ref_df[shared].copy())
    curr_subset = _coerce_types(curr_df[shared].copy())

    try:
        result = _run_evidently(ref_subset, curr_subset, shared)
    except ImportError:
        logger.warning("Evidently not installed — using scipy KS fallback.")
        result = _scipy_fallback(ref_subset, curr_subset, shared)
    except Exception as exc:
        logger.error("Evidently failed (%s) — using scipy KS fallback.", exc)
        result = _scipy_fallback(ref_subset, curr_subset, shared)

    result_path = REPORTS_DIR / "monitoring_result.json"
    with open(result_path, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    logger.info("Monitoring result → %s", result_path)

    status = "DRIFT DETECTED" if result.get("drift_detected") else "No significant drift"
    logger.info("═══ MONITORING COMPLETE — %s ═══", status)
    return result


def _run_evidently(ref: pd.DataFrame, curr: pd.DataFrame, shared: list) -> dict:
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.report import Report

    col_mapping = ColumnMapping(
        target=TARGET_COLUMN if TARGET_COLUMN in shared else None,
        numerical_features=[c for c in NUMERICAL_FEATURES + TEMPORAL_FEATURES if c in shared],
        categorical_features=[c for c in CATEGORICAL_FEATURES if c in shared],
    )

    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=ref, current_data=curr, column_mapping=col_mapping)
    drift_html = REPORTS_DIR / "data_drift_report.html"
    drift_report.save_html(str(drift_html))

    quality_report = Report(metrics=[DataQualityPreset()])
    quality_report.run(reference_data=ref, current_data=curr, column_mapping=col_mapping)
    quality_html = REPORTS_DIR / "data_quality_report.html"
    quality_report.save_html(str(quality_html))

    drift_share = 0.0
    n_drifted = 0
    try:
        res = drift_report.as_dict()["metrics"][0]["result"]
        drift_share = float(res.get("share_of_drifted_columns", 0.0))
        n_drifted = int(res.get("number_of_drifted_columns", 0))
    except (KeyError, IndexError, TypeError):
        pass

    return {
        "run_time": datetime.now().isoformat(),
        "monitoring_engine": "evidently_ai",
        "drift_detected": drift_share > DRIFT_SHARE_THRESHOLD,
        "drift_share": round(drift_share, 4),
        "n_drifted_columns": n_drifted,
        "reference_rows": len(ref),
        "current_rows": len(curr),
        "drift_report": str(drift_html),
        "quality_report": str(quality_html),
    }


def _scipy_fallback(ref: pd.DataFrame, curr: pd.DataFrame, cols: list) -> dict:
    from scipy import stats

    numeric_cols = [c for c in cols
                    if c in ref.columns and pd.api.types.is_numeric_dtype(ref[c])]
    drifted = []
    for col in numeric_cols:
        a, b = ref[col].dropna(), curr[col].dropna()
        if len(a) and len(b):
            _, p = stats.ks_2samp(a, b)
            if p < 0.05:
                drifted.append(col)
    share = len(drifted) / max(len(numeric_cols), 1)
    return {
        "run_time": datetime.now().isoformat(),
        "monitoring_engine": "scipy_ks_fallback",
        "drift_detected": share > DRIFT_SHARE_THRESHOLD,
        "drift_share": round(share, 4),
        "drifted_columns": drifted,
        "reference_rows": len(ref),
        "current_rows": len(curr),
    }


# ── Continuous (lifecycle-spanning) runner ───────────────────────────
def _loop(interval: int):
    logger.info("Continuous monitoring every %ds (Ctrl-C to stop)", interval)
    while True:
        try:
            run_monitoring()
        except FileNotFoundError as exc:
            logger.warning("Waiting for reference data: %s", exc)
        except Exception as exc:  # pragma: no cover - keep the daemon alive
            logger.error("Monitoring cycle error: %s", exc)
        time.sleep(interval)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evidently AI drift monitoring")
    parser.add_argument("--loop", action="store_true",
                        help="run continuously (lifecycle-spanning monitoring)")
    parser.add_argument("--interval", type=int, default=300,
                        help="seconds between cycles when --loop is set")
    args = parser.parse_args()

    if args.loop:
        _loop(args.interval)
    else:
        print(json.dumps(run_monitoring(), indent=2, default=str))
