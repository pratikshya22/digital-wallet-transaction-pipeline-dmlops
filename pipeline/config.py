"""
config.py — Shared configuration and Redis helpers for the pipeline.

All modules import from here so environment changes are made in one place.
Redis is used as the inter-stage data bus: every pipeline stage reads its
inputs from Redis and writes its outputs back to Redis using Arrow IPC
serialisation for DataFrames and JSON for small metadata objects.
"""
from urllib.parse import quote_plus
import io
import json
import os
import pickle
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import redis as _redis_module

# ── Paths ────────────────────────────────────────────────────────────
DATA_PATH  = Path(os.getenv("DATA_PATH",  "/app/digital_wallet_transactions.csv"))
MODEL_DIR  = Path(os.getenv("MODEL_PATH", "/app/models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "/app/reports"))

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── MariaDB ColumnStore ──────────────────────────────────────────────
MARIADB_HOST     = os.getenv("MARIADB_HOST",     "mariadb")
MARIADB_PORT     = int(os.getenv("MARIADB_PORT", "3306"))
MARIADB_USER     = os.getenv("MARIADB_USER",     "pratikshya")
MARIADB_PASSWORD = os.getenv("MARIADB_PASSWORD")
MARIADB_DATABASE = os.getenv("MARIADB_DATABASE", "digital_wallet")

if not MARIADB_PASSWORD:
    raise RuntimeError("MARIADB_PASSWORD must be configured")

MARIADB_URI = (
    f"mysql+pymysql://{MARIADB_USER}:{quote_plus(MARIADB_PASSWORD)}"
    f"@{MARIADB_HOST}:{MARIADB_PORT}/{MARIADB_DATABASE}"
)

# ── MLflow ───────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI    = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "digital_wallet_transaction_status")
REGISTERED_MODEL_NAME  = os.getenv("REGISTERED_MODEL_NAME", "digital_wallet_transaction_classifier")

# ── Redis (inter-stage data bus) ─────────────────────────────────────
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# Redis key namespace — all pipeline keys share this prefix
REDIS_NS = "pipeline"
# Default TTL: 24 hours (enough for a full daily DAG run)
REDIS_TTL = 86400

# ── Feature schema ───────────────────────────────────────────────────
TARGET_COLUMN = "transaction_status"

NUMERICAL_FEATURES  = ["product_amount", "transaction_fee", "cashback", "loyalty_points"]
CATEGORICAL_FEATURES = ["payment_method", "device_type", "product_category", "location"]
TEMPORAL_FEATURES   = ["day_of_week", "month", "quarter"]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + TEMPORAL_FEATURES

# ── Model training ───────────────────────────────────────────────────
TEST_SIZE       = 0.15
VALIDATION_SIZE = 0.15
RANDOM_STATE    = 42
CV_FOLDS        = 3          # 3-fold is faster and more stable for the tiny minority classes
SCORING_METRIC  = "f1_macro"


# ════════════════════════════════════════════════════════════════════
# Redis helpers — used by every pipeline stage
# ════════════════════════════════════════════════════════════════════

def get_redis() -> _redis_module.Redis:
    """Return a Redis client connected to the configured host."""
    return _redis_module.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)


def redis_set_arrow(r: _redis_module.Redis, key: str, df: pd.DataFrame) -> None:
    """Serialise a DataFrame as Arrow IPC stream bytes and store in Redis."""
    buf = io.BytesIO()
    table = pa.Table.from_pandas(df, preserve_index=False)
    with ipc.new_stream(buf, table.schema) as writer:
        writer.write_table(table)
    r.set(f"{REDIS_NS}:{key}", buf.getvalue(), ex=REDIS_TTL)


def redis_get_arrow(r: _redis_module.Redis, key: str) -> pd.DataFrame:
    """Read Arrow IPC bytes from Redis and return a pandas DataFrame."""
    raw = r.get(f"{REDIS_NS}:{key}")
    if raw is None:
        raise KeyError(f"Redis key '{REDIS_NS}:{key}' not found. "
                       "Did the previous pipeline stage complete?")
    reader = ipc.open_stream(io.BytesIO(raw))
    return reader.read_all().to_pandas()


def redis_set_json(r: _redis_module.Redis, key: str, obj) -> None:
    """Store a JSON-serialisable object in Redis."""
    r.set(f"{REDIS_NS}:{key}", json.dumps(obj, default=str), ex=REDIS_TTL)


def redis_get_json(r: _redis_module.Redis, key: str):
    """Retrieve and deserialise a JSON object from Redis."""
    raw = r.get(f"{REDIS_NS}:{key}")
    if raw is None:
        raise KeyError(f"Redis key '{REDIS_NS}:{key}' not found.")
    return json.loads(raw)


def redis_set_pickle(r: _redis_module.Redis, key: str, obj) -> None:
    """Pickle an object and store it in Redis."""
    r.set(f"{REDIS_NS}:{key}", pickle.dumps(obj), ex=REDIS_TTL)


def redis_get_pickle(r: _redis_module.Redis, key: str):
    """Retrieve and unpickle an object from Redis."""
    raw = r.get(f"{REDIS_NS}:{key}")
    if raw is None:
        raise KeyError(f"Redis key '{REDIS_NS}:{key}' not found.")
    return pickle.loads(raw)
