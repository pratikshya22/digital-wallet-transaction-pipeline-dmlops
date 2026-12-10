"""
preprocessing.py — EDA + Feature Engineering  (Redis → process → Redis)
========================================================================
Stage 3 of the Airflow pipeline.

Reads the ML-ready feature DataFrame from Redis (written by etl.py), runs a
concise EDA / data-quality pass, fits a SINGLE scikit-learn ColumnTransformer
on the training split, transforms every split, and writes the splits back to
Redis for the training stage.

Design principle — *train/serve parity*
───────────────────────────────────────
The fitted ``preprocessor`` is built only from **standard scikit-learn
transformers** (SimpleImputer, RobustScaler, StandardScaler, OneHotEncoder).
It accepts the *raw* feature DataFrame (the 11 columns below) and returns the
exact model-ready matrix.  Because it uses no custom classes, the same pickle
unpickles cleanly inside the FastAPI container, guaranteeing that the serving
transform is identical to the training transform.

Redis keys consumed
  pipeline:ml_features            (Arrow IPC, from etl.py)

Redis keys produced
  pipeline:X_train / y_train      (Arrow IPC / JSON)
  pipeline:X_val  / y_val
  pipeline:X_test / y_test
  pipeline:feature_names          (JSON list)
  pipeline:preprocessor           (pickle bytes — standard sklearn ColumnTransformer)
  pipeline:label_encoder          (pickle bytes)
  pipeline:class_weights          (JSON dict — class index → weight)
  pipeline:eda_report             (JSON — missingness, skew, class balance, …)

Also writes a RAW reference Parquet (un-transformed features + target) to
MODEL_DIR for the monitoring stage so drift is computed on comparable data.
"""

import json
import logging
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.class_weight import compute_class_weight

from pipeline.config import (
    CATEGORICAL_FEATURES,
    MODEL_DIR,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEMPORAL_FEATURES,
    TEST_SIZE,
    VALIDATION_SIZE,
    get_redis,
    redis_get_arrow,
    redis_set_arrow,
    redis_set_json,
    redis_set_pickle,
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# Directory where all EDA plots are saved
PLOT_DIR = Path(os.environ.get("EDA_PLOT_DIR", "/app/reports/eda_plots"))


# ═══════════════════════════════════════════════════════════════════════════
# EDA  (reporting only — does not affect the fitted transform)
# ═══════════════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame, target_col: str) -> dict:
    """Compute a compact EDA report and save a few plots to PLOT_DIR."""
    report: dict = {}
    num_cols = [c for c in NUMERICAL_FEATURES + TEMPORAL_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report["missing_pct"] = missing_pct[missing_pct > 0].to_dict()

    # Class balance
    vc = df[target_col].value_counts()
    report["class_distribution"] = vc.to_dict()
    report["class_imbalance_ratio"] = float(vc.max() / max(vc.min(), 1))

    # Skewness
    report["skewness"] = {c: round(float(df[c].skew()), 3) for c in num_cols}
    report["high_skew_cols"] = [c for c, s in report["skewness"].items() if abs(s) > 1.0]

    # Cardinality
    report["cardinality"] = {c: int(df[c].nunique()) for c in cat_cols}

    # Plots (best-effort — never fail the pipeline on a plotting error)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style="whitegrid", palette="muted", font_scale=0.9)
        PLOT_DIR.mkdir(parents=True, exist_ok=True)

        # Class balance bar
        fig, ax = plt.subplots(figsize=(7, 4))
        vc.plot.bar(ax=ax, color=sns.color_palette("muted", len(vc)), edgecolor="none")
        ax.set_title(f"Class Distribution (imbalance ≈ {report['class_imbalance_ratio']:.1f}×)")
        ax.set_ylabel("Count")
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height()):,}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOT_DIR / "class_balance.png", dpi=110); plt.close(fig)

        # Numeric distributions
        if num_cols:
            ncol = min(4, len(num_cols)); nrow = (len(num_cols) + ncol - 1) // ncol
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.5 * nrow))
            axes = np.atleast_1d(axes).flatten()
            for i, c in enumerate(num_cols):
                df[c].dropna().plot.hist(bins=40, ax=axes[i], color="#4C72B0", alpha=0.85)
                axes[i].set_title(f"{c} (skew={report['skewness'].get(c, 0):.2f})", fontsize=8)
            for j in range(len(num_cols), len(axes)):
                axes[j].set_visible(False)
            fig.suptitle("Numeric Feature Distributions")
            fig.tight_layout(); fig.savefig(PLOT_DIR / "numeric_distributions.png", dpi=110); plt.close(fig)

        # Correlation heatmap
        if len(num_cols) > 1:
            corr = df[num_cols].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(1.1 * len(num_cols) + 2, 1.0 * len(num_cols) + 1))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
            ax.set_title("Pearson Correlation")
            fig.tight_layout(); fig.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=110); plt.close(fig)

        logger.info("EDA plots saved → %s", PLOT_DIR)
    except Exception as exc:  # pragma: no cover - plotting is non-critical
        logger.warning("EDA plotting skipped: %s", exc)

    logger.info("EDA: classes=%s imbalance=%.1fx high_skew=%s",
                report["class_distribution"], report["class_imbalance_ratio"],
                report["high_skew_cols"])
    return report


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessor  (standard sklearn only → portable across containers)
# ═══════════════════════════════════════════════════════════════════════════

def build_preprocessor(num_cols, cat_cols, temp_cols) -> ColumnTransformer:
    """
    Build a single ColumnTransformer over the RAW feature columns:
      • numeric   → median impute + RobustScaler  (robust to skew/outliers)
      • categorical → most-frequent impute + OneHotEncoder(ignore unknown)
      • temporal  → median impute + StandardScaler

    Returns a transformer that maps the raw 11-column DataFrame to the
    model-ready matrix.  Used by BOTH training and the serving API.
    """
    num_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    cat_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    temp_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    if temp_cols:
        transformers.append(("temporal", temp_pipe, temp_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def run_preprocessing(plot_dir: str | None = None, ref_dir: str | None = None) -> dict:
    """Execute EDA + preprocessing.  Returns a summary dict."""
    if plot_dir:
        global PLOT_DIR
        PLOT_DIR = Path(plot_dir)
    ref_path_dir = Path(ref_dir) if ref_dir else MODEL_DIR

    logger.info("═══ PREPROCESSING START ═══")
    r = get_redis()

    # 1. Load raw features ----------------------------------------------------
    logger.info("Reading pipeline:ml_features from Redis …")
    df = redis_get_arrow(r, "ml_features")
    logger.info("Loaded %d rows × %d cols", *df.shape)

    target_col = TARGET_COLUMN if TARGET_COLUMN in df.columns else df.columns[-1]

    # 2. EDA ------------------------------------------------------------------
    eda_report = run_eda(df, target_col)
    redis_set_json(r, "eda_report", eda_report)

    # 3. Feature / target selection ------------------------------------------
    num_cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    temp_cols = [c for c in TEMPORAL_FEATURES if c in df.columns]
    raw_feature_cols = num_cols + cat_cols + temp_cols

    X = df[raw_feature_cols].copy()
    y = df[target_col].astype(str).copy()

    # 4. Stratified 70/15/15 split -------------------------------------------
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    val_frac = VALIDATION_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, random_state=RANDOM_STATE, stratify=y_tmp
    )
    logger.info("Split — Train: %d | Val: %d | Test: %d",
                len(X_train), len(X_val), len(X_test))

    # 5. Fit preprocessor on TRAIN only --------------------------------------
    preprocessor = build_preprocessor(num_cols, cat_cols, temp_cols)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    logger.info("Feature count after encoding: %d", len(feature_names))

    # 6. Encode target labels -------------------------------------------------
    le = LabelEncoder().fit(y)
    y_train_enc = le.transform(y_train).tolist()
    y_val_enc = le.transform(y_val).tolist()
    y_test_enc = le.transform(y_test).tolist()
    logger.info("Label classes: %s", le.classes_.tolist())

    # 7. Class weights (train only) ------------------------------------------
    classes = np.unique(y_train_enc)
    raw_weights = compute_class_weight("balanced", classes=classes, y=np.array(y_train_enc))
    class_weights = {int(c): float(w) for c, w in zip(classes, raw_weights)}
    logger.info("Class weights: %s", class_weights)

    # 8. Write splits + metadata to Redis ------------------------------------
    for split_name, X_arr, y_enc in [
        ("train", X_train_t, y_train_enc),
        ("val", X_val_t, y_val_enc),
        ("test", X_test_t, y_test_enc),
    ]:
        redis_set_arrow(r, f"X_{split_name}", pd.DataFrame(X_arr, columns=feature_names))
        redis_set_json(r, f"y_{split_name}", y_enc)

    redis_set_json(r, "feature_names", feature_names)
    redis_set_pickle(r, "preprocessor", preprocessor)
    redis_set_pickle(r, "label_encoder", le)
    redis_set_json(r, "class_weights", class_weights)
    logger.info("Wrote splits, preprocessor, label_encoder, class_weights to Redis")

    # 9. Persist artefacts to disk -------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ref_path_dir.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "preprocessor.pkl", "wb") as fh:
        pickle.dump(preprocessor, fh)
    with open(MODEL_DIR / "label_encoder.pkl", "wb") as fh:
        pickle.dump(le, fh)
    with open(MODEL_DIR / "eda_report.json", "w") as fh:
        json.dump(eda_report, fh, indent=2, default=str)

    # RAW reference for monitoring (un-transformed features + target) --------
    ref_df = X_train.copy()
    ref_df[target_col] = y_train.values
    ref_parquet = ref_path_dir / "reference_data.parquet"
    pq.write_table(pa.Table.from_pandas(ref_df, preserve_index=False), str(ref_parquet))
    logger.info("Raw reference data → %s (%d rows)", ref_parquet, len(ref_df))

    result = {
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "test_rows": len(X_test),
        "feature_count": len(feature_names),
        "target_classes": le.classes_.tolist(),
        "feature_names": feature_names,
        "class_weights": class_weights,
        "reference_parquet": str(ref_parquet),
    }
    redis_set_json(r, "preprocessing_result", result)
    logger.info("═══ PREPROCESSING COMPLETE ═══")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_preprocessing()
