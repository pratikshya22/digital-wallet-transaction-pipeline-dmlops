"""
etl.py — Extract, Transform, Load  →  MariaDB ColumnStore + Redis
==================================================================
Stage 2 of the Airflow pipeline.

Extract  : Read raw CSV with Apache Arrow (columnar, multi-threaded)
Transform: Decompose flat file into star-schema dimensions + fact table
Load     : Bulk-insert into MariaDB ColumnStore (columnar OLAP store)
Bus      : Write ML-ready feature DataFrame to Redis as Arrow IPC bytes
           so the next stage (preprocessing) can read without a DB query.

Why ETL over ELT?
    MariaDB ColumnStore is optimised for analytical reads, not complex
    SQL transformations.  Structural decomposition is cleaner in Python.

Redis key written: pipeline:ml_features  (Arrow IPC bytes, TTL 24 h)
"""

import logging
from datetime import datetime

import pandas as pd
import pyarrow.csv as pv
from sqlalchemy import create_engine, text

from pipeline.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MARIADB_URI,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    get_redis,
    redis_set_arrow,
    redis_set_json,
)

logger = logging.getLogger(__name__)


# ── DB helpers ───────────────────────────────────────────────────────

def _get_engine():
    return create_engine(MARIADB_URI, echo=False)


def _truncate_and_load(engine, table_name: str, df: pd.DataFrame) -> int:
    """Delete all rows then bulk-insert df into table_name."""
    with engine.begin() as conn:
        conn.execute(text(f"DELETE FROM `{table_name}`"))
    if df.empty:
        return 0
    cols = list(df.columns)
    col_clause   = ", ".join(f"`{c}`" for c in cols)
    placeholders = ", ".join(["%s"] * len(cols))
    sql = f"INSERT INTO `{table_name}` ({col_clause}) VALUES ({placeholders})"
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        # Replace NaN with None so PyMySQL passes NULL correctly
        rows = df.where(pd.notnull(df), None).values.tolist()
        cur.executemany(sql, rows)
        raw.commit()
    finally:
        raw.close()
    logger.info("Loaded %d rows → %s", len(df), table_name)
    return len(df)


# ── Star schema builders ─────────────────────────────────────────────

def _dim_user(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["user_id", "device_type", "location"]]
        .drop_duplicates("user_id")
        .reset_index(drop=True)
    )


def _dim_merchant(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["merchant_id", "merchant_name"]]
        .drop_duplicates("merchant_id")
        .reset_index(drop=True)
    )


def _dim_product(df: pd.DataFrame) -> pd.DataFrame:
    dim = (
        df[["product_category", "product_name"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    dim.index += 1
    dim.index.name = "product_id"
    return dim.reset_index()


def _dim_date(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(df["transaction_date"]).dt.date.unique()
    rows = []
    for d in sorted(dates):
        dt = datetime.combine(d, datetime.min.time())
        rows.append({
            "date_id":     int(dt.strftime("%Y%m%d")),
            "full_date":   d,
            "day_of_week": dt.weekday(),
            "month":       dt.month,
            "quarter":     (dt.month - 1) // 3 + 1,
            "year":        dt.year,
        })
    return pd.DataFrame(rows)


def _fact_transaction(
    df: pd.DataFrame,
    dim_product: pd.DataFrame,
    dim_date: pd.DataFrame,
) -> pd.DataFrame:
    work = df.copy()
    product_map = dim_product.set_index(["product_category", "product_name"])["product_id"]
    work["product_id"] = pd.MultiIndex.from_frame(
        work[["product_category", "product_name"]]
    ).map(product_map)
    work["date_id"] = (
        pd.to_datetime(work["transaction_date"]).dt.strftime("%Y%m%d").astype(int)
    )
    return work[[
        "transaction_id", "user_id", "merchant_id", "product_id", "date_id",
        "product_amount", "transaction_fee", "cashback", "loyalty_points",
        "payment_method", TARGET_COLUMN,
    ]].copy()


# ── ML feature extraction ────────────────────────────────────────────

def _build_ml_features(df: pd.DataFrame, dim_date: pd.DataFrame) -> pd.DataFrame:
    """
    Build the flat ML-ready feature table from the raw DataFrame.
    Temporal features are derived here (consistent with dim_date).
    This table is written to Redis so preprocessing skips the DB JOIN.
    """
    ml = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]].copy()
    dt_series = pd.to_datetime(df["transaction_date"])
    ml["day_of_week"] = dt_series.dt.dayofweek
    ml["month"]       = dt_series.dt.month
    ml["quarter"]     = dt_series.dt.quarter
    return ml.reset_index(drop=True)


# ── Public API ───────────────────────────────────────────────────────

def run_etl(csv_path: str = None) -> dict:
    """
    Execute the full ETL pipeline:
      1. Extract  — read CSV with Apache Arrow
      2. Transform — decompose into star schema
      3. Load     — bulk-insert into MariaDB ColumnStore
      4. Bus      — write ML feature table to Redis

    Returns metadata dict stored in Redis as pipeline:etl_result.
    """
    path = str(csv_path or DATA_PATH)
    logger.info("═══ ETL START ═══")

    # ── Extract ──────────────────────────────────────────────
    logger.info("Reading %s with Apache Arrow ...", path)
    table = pv.read_csv(path)
    df = table.to_pandas()
    logger.info("Extracted %d rows × %d cols", *df.shape)

    # ── Transform ────────────────────────────────────────────
    dim_user     = _dim_user(df)
    dim_merchant = _dim_merchant(df)
    dim_product  = _dim_product(df)
    dim_date     = _dim_date(df)
    fact         = _fact_transaction(df, dim_product, dim_date)
    ml_features  = _build_ml_features(df, dim_date)

    logger.info(
        "Dimensions: user=%d, merchant=%d, product=%d, date=%d | Fact=%d rows",
        len(dim_user), len(dim_merchant), len(dim_product), len(dim_date), len(fact),
    )

    # ── Load into MariaDB ColumnStore ─────────────────────────
    engine = _get_engine()
    try:
        _truncate_and_load(engine, "dim_user",            dim_user)
        _truncate_and_load(engine, "dim_merchant",        dim_merchant)
        _truncate_and_load(engine, "dim_product",         dim_product)
        _truncate_and_load(engine, "dim_date",            dim_date)
        # fact_transaction lives in the ColumnStore columnar engine
        _truncate_and_load(engine, "fact_transaction",    fact)
        # staging keeps a raw copy for ad-hoc analysis
        _truncate_and_load(engine, "staging_transactions", df)
    finally:
        engine.dispose()

    # ── Write ML features to Redis (Arrow IPC) ────────────────
    r = get_redis()
    redis_set_arrow(r, "ml_features", ml_features)
    logger.info(
        "ML feature table written to Redis (pipeline:ml_features) — %d rows",
        len(ml_features),
    )

    result = {
        "rows_extracted": len(df),
        "fact_rows_loaded": len(fact),
        "dimensions": {
            "user": len(dim_user),
            "merchant": len(dim_merchant),
            "product": len(dim_product),
            "date": len(dim_date),
        },
        "ml_feature_cols": ml_features.columns.tolist(),
    }
    redis_set_json(r, "etl_result", result)
    logger.info("═══ ETL COMPLETE ═══")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_etl()
