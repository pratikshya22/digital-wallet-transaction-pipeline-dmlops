"""
train.py — Model Training with MLflow Tracking  (reads from Redis)
==================================================================
Stage 4 (train_model) of the Airflow pipeline.

FAST by design — tuned for a small (~5k rows), heavily imbalanced dataset:
  • 3 complementary models: LogisticRegression, RandomForest, XGBoost
  • Imbalance handled uniformly via per-sample weights (balanced) — no SMOTE
  • Tiny, hand-picked hyperparameter grids scored with a 3-fold CV that
    correctly threads ``sample_weight`` through every fold
  • No stacking / no SHAP — the heavy bits that made the old version crawl
  • Whole stage completes in seconds on CPU

MLflow
  • One parent run per pipeline execution, one nested run per model
  • Logs CV/val/test macro-F1, weighted-F1, per-class P/R/F1, accuracy,
    balanced-accuracy, log-loss, ROC-AUC (OvR), confusion-matrix PNG,
    classification report, and feature-importance CSV/PNG
  • Best model (by validation macro-F1) is registered in the Model Registry
    as ``digital_wallet_transaction_classifier`` with alias ``champion``

Redis keys consumed
  pipeline:X_train / y_train / X_val / y_val / X_test / y_test
  pipeline:feature_names / label_encoder / class_weights

Redis keys produced
  pipeline:model_metadata
"""

import json
import logging
import pickle
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from pipeline.config import (
    CV_FOLDS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    get_redis,
    redis_get_arrow,
    redis_get_json,
    redis_get_pickle,
    redis_set_json,
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:  # pragma: no cover
    HAS_PLOT = False

# Explicit serving requirements for logged models — avoids MLflow's slow
# (~1 min/model) automatic environment inference at log time.
_PIP_REQS = ["scikit-learn", "xgboost", "numpy", "pandas", "scipy"]


# ═══════════════════════════════════════════════════════════════════════════
# Model catalogue — small, complementary, fast
# ═══════════════════════════════════════════════════════════════════════════

def _model_catalogue() -> dict:
    """Return {name: (factory, [param dicts])}. factory(**params) -> estimator."""
    return {
        "LogisticRegression": (
            lambda **p: LogisticRegression(
                solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE, **p
            ),
            [{"C": 0.1}, {"C": 1.0}],
        ),
        "RandomForest": (
            lambda **p: RandomForestClassifier(
                n_estimators=150, n_jobs=1, random_state=RANDOM_STATE, **p
            ),
            [
                {"max_depth": None, "min_samples_leaf": 1},
                {"max_depth": 12, "min_samples_leaf": 2},
            ],
        ),
        "XGBoost": (
            lambda **p: XGBClassifier(
                tree_method="hist", n_estimators=150, subsample=0.9,
                colsample_bytree=0.9, eval_metric="mlogloss", n_jobs=1,
                random_state=RANDOM_STATE, **p
            ),
            [
                {"max_depth": 4, "learning_rate": 0.1},
                {"max_depth": 6, "learning_rate": 0.05},
            ],
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _sample_weight(y: np.ndarray, class_weights: dict) -> np.ndarray:
    return np.array([class_weights.get(int(c), 1.0) for c in y], dtype=float)


def _cv_score(factory, params, X, y, sw, cv) -> tuple[float, float]:
    """3-fold CV macro-F1 with sample_weight correctly applied per fold."""
    scores = []
    for tr_idx, va_idx in cv.split(X, y):
        est = factory(**params)
        est.fit(X[tr_idx], y[tr_idx], sample_weight=sw[tr_idx])
        pred = est.predict(X[va_idx])
        scores.append(f1_score(y[va_idx], pred, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def _metrics(estimator, X, y_true, classes, prefix) -> dict:
    y_pred = estimator.predict(X)
    m = {
        f"{prefix}_f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}_f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        f"{prefix}_precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}_recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    per_f1 = f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    for idx, cls in enumerate(classes):
        m[f"{prefix}_f1_class_{cls}"] = float(per_f1[idx])
    if hasattr(estimator, "predict_proba"):
        try:
            proba = estimator.predict_proba(X)
            m[f"{prefix}_log_loss"] = float(log_loss(y_true, proba, labels=classes))
            if len(classes) == 2:
                m[f"{prefix}_auc_roc"] = float(roc_auc_score(y_true, proba[:, 1]))
            else:
                m[f"{prefix}_auc_roc_ovr"] = float(
                    roc_auc_score(y_true, proba, multi_class="ovr",
                                  average="macro", labels=classes)
                )
        except Exception as exc:
            logger.warning("Probabilistic metrics failed (%s): %s", prefix, exc)
    return m


def _log_confusion(estimator, X_test, y_test, class_labels, name):
    if not HAS_PLOT:
        return
    try:
        cm = confusion_matrix(y_test, estimator.predict(X_test))
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_labels, yticklabels=class_labels, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        fig.tight_layout()
        path = MODEL_DIR / f"{name}_confusion_matrix.png"
        fig.savefig(path, dpi=110); plt.close(fig)
        mlflow.log_artifact(str(path), "plots")
    except Exception as exc:
        logger.warning("Confusion-matrix plot failed: %s", exc)


def _log_feature_importance(estimator, feature_names, name):
    import pandas as pd
    fi = None
    if hasattr(estimator, "feature_importances_"):
        fi = pd.Series(estimator.feature_importances_, index=feature_names)
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        coef = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef.ravel())
        fi = pd.Series(coef, index=feature_names)
    if fi is None:
        return
    fi = fi.sort_values(ascending=False)
    csv_path = MODEL_DIR / f"{name}_feature_importance.csv"
    fi.to_csv(csv_path, header=["importance"])
    mlflow.log_artifact(str(csv_path), "plots")
    if HAS_PLOT:
        try:
            top = fi.head(20)
            fig, ax = plt.subplots(figsize=(8, max(3, len(top) // 3)))
            top[::-1].plot.barh(ax=ax, color="#4C72B0")
            ax.set_title(f"Top Feature Importances — {name}")
            fig.tight_layout()
            png = MODEL_DIR / f"{name}_feature_importance.png"
            fig.savefig(png, dpi=110); plt.close(fig)
            mlflow.log_artifact(str(png), "plots")
        except Exception as exc:
            logger.warning("Feature-importance plot failed: %s", exc)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run_training() -> dict:
    logger.info("═══ MODEL TRAINING START ═══")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    r = get_redis()
    logger.info("Loading splits from Redis …")
    X_train = redis_get_arrow(r, "X_train").values
    X_val = redis_get_arrow(r, "X_val").values
    X_test = redis_get_arrow(r, "X_test").values
    y_train = np.array(redis_get_json(r, "y_train"))
    y_val = np.array(redis_get_json(r, "y_val"))
    y_test = np.array(redis_get_json(r, "y_test"))

    feature_names = redis_get_json(r, "feature_names")
    le = redis_get_pickle(r, "label_encoder")
    class_weights = {int(k): v for k, v in (redis_get_json(r, "class_weights") or {}).items()}

    classes = np.unique(y_train)
    class_labels = [str(c) for c in le.classes_]
    sw_train = _sample_weight(y_train, class_weights)

    logger.info("Train=%d Val=%d Test=%d | Features=%d | Classes=%s",
                len(y_train), len(y_val), len(y_test), X_train.shape[1], class_labels)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    catalogue = _model_catalogue()

    best = {"name": "", "val_f1": -1.0, "estimator": None, "run_id": ""}
    cv_scores_all = {}

    with mlflow.start_run(run_name="training_pipeline") as parent_run:
        mlflow.set_tags({
            "pipeline_stage": "training",
            "n_train_samples": len(y_train),
            "n_features": X_train.shape[1],
            "n_classes": len(classes),
            "imbalance_strategy": "balanced_sample_weight",
        })

        for name, (factory, grid) in catalogue.items():
            logger.info("── Training %s ──", name)
            with mlflow.start_run(run_name=name, nested=True) as child:
                # Tiny CV grid search (sample_weight-aware)
                best_params, best_cv, best_cv_std = None, -1.0, 0.0
                for params in grid:
                    mean_f1, std_f1 = _cv_score(factory, params, X_train, y_train, sw_train, cv)
                    if mean_f1 > best_cv:
                        best_cv, best_cv_std, best_params = mean_f1, std_f1, params
                cv_scores_all[name] = best_cv

                # Refit best params on full train
                estimator = factory(**best_params)
                estimator.fit(X_train, y_train, sample_weight=sw_train)

                val_m = _metrics(estimator, X_val, y_val, classes, "val")
                test_m = _metrics(estimator, X_test, y_test, classes, "test")

                mlflow.log_params({k: v for k, v in best_params.items()})
                mlflow.log_metrics({
                    "cv_f1_macro": best_cv,
                    "cv_f1_macro_std": best_cv_std,
                    **val_m, **test_m,
                })
                mlflow.set_tag("model_type", name)

                _log_confusion(estimator, X_test, y_test, class_labels, name)
                _log_feature_importance(estimator, feature_names, name)

                report = classification_report(
                    y_test, estimator.predict(X_test),
                    target_names=class_labels, zero_division=0,
                )
                rep_path = MODEL_DIR / f"{name}_classification_report.txt"
                rep_path.write_text(report)
                mlflow.log_artifact(str(rep_path), "plots")

                signature = infer_signature(X_train, estimator.predict(X_train))
                # Pass pip_requirements explicitly to skip MLflow's slow
                # environment inference (it was adding ~1 min per model).
                mlflow.sklearn.log_model(
                    estimator, artifact_path="model", signature=signature,
                    pip_requirements=_PIP_REQS,
                )

                val_f1 = val_m["val_f1_macro"]
                logger.info("%s | CV=%.4f | Val-F1=%.4f | Test-F1=%.4f",
                            name, best_cv, val_f1, test_m["test_f1_macro"])

                if val_f1 > best["val_f1"]:
                    best = {"name": name, "val_f1": val_f1,
                            "estimator": estimator, "run_id": child.info.run_id}

        mlflow.log_metric("best_val_f1_macro", best["val_f1"])
        mlflow.set_tag("best_model", best["name"])

    logger.info("Best model: %s (Val Macro-F1=%.4f)", best["name"], best["val_f1"])

    # Save best model locally (shared volume → consumed by FastAPI) -----------
    model_path = MODEL_DIR / "best_model.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(best["estimator"], fh)

    # Register the best model in the MLflow Model Registry --------------------
    registry_version = None
    try:
        reg = mlflow.register_model(
            f"runs:/{best['run_id']}/model", REGISTERED_MODEL_NAME
        )
        registry_version = reg.version
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME, "champion", reg.version
        )
        logger.info("Registered %s v%s as alias 'champion'",
                    REGISTERED_MODEL_NAME, reg.version)
    except Exception as exc:
        logger.warning("Model registration skipped: %s", exc)

    metadata = {
        "best_model_name": best["name"],
        "best_val_f1_macro": best["val_f1"],
        "mlflow_run_id": best["run_id"],
        "registered_model": REGISTERED_MODEL_NAME,
        "registry_version": registry_version,
        "target_classes": le.classes_.tolist(),
        "model_path": str(model_path),
        "cv_scores_all": cv_scores_all,
    }
    redis_set_json(get_redis(), "model_metadata", metadata)
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    logger.info("═══ TRAINING COMPLETE — Best: %s (Val Macro-F1=%.4f) ═══",
                best["name"], best["val_f1"])
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_training()
