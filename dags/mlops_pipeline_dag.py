"""
mlops_pipeline_dag.py — Digital Wallet MLOps Training Pipeline
==============================================================
DAG ID  : digital_wallet_mlops_pipeline
Schedule: @daily  (also triggerable manually from the Airflow UI / REST API)

Pipeline flow (strictly linear):

  create_schema ─► validate_data ─► etl_ingest ─► preprocess_features ─► train_model
        │               │               │                 │                   │
   ColumnStore      Great Exp.       Apache Arrow      Redis (read/write)   Redis (read)
   star schema     (raw CSV)     + MariaDB ColumnStore  Arrow IPC splits    MLflow logs
                                  (columnar warehouse)                      + registry

Storage & transfer choices (assessment requirements):
  • MariaDB ColumnStore is the columnar data warehouse (star schema, OLAP).
  • Redis is the intermediate data-storage bus between Airflow stages —
    every stage reads its inputs from Redis and writes its outputs back as
    Arrow IPC bytes / JSON / pickle.

MONITORING IS DELIBERATELY NOT PART OF THIS DAG.
  Monitoring is an ongoing activity that spans the ENTIRE system lifecycle,
  not just the training stage.  It therefore runs as its own independent,
  always-on service (the ``monitoring`` container, ``python -m pipeline.monitor
  --loop``) and never as an Airflow task here.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops_team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


def _create_schema(**_):
    import logging
    logging.basicConfig(level=logging.INFO)
    from pipeline.schema import create_schema
    return create_schema()


def _validate(**_):
    import logging
    logging.basicConfig(level=logging.INFO)
    from pipeline.validate_data import run_validation
    return run_validation()


def _etl(**_):
    import logging
    logging.basicConfig(level=logging.INFO)
    from pipeline.etl import run_etl
    return run_etl()


def _preprocess(**_):
    import logging
    logging.basicConfig(level=logging.INFO)
    from pipeline.preprocessing import run_preprocessing
    return run_preprocessing()


def _train(**_):
    import logging
    logging.basicConfig(level=logging.INFO)
    from pipeline.train import run_training
    return run_training()


with DAG(
    dag_id="digital_wallet_mlops_pipeline",
    default_args=default_args,
    description=(
        "End-to-end MLOps training pipeline: schema → validate → "
        "ETL (MariaDB ColumnStore) → preprocess (Redis bus) → train (MLflow)"
    ),
    schedule="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "digital_wallet", "columnstore", "redis", "mlflow"],
) as dag:

    create_schema = PythonOperator(
        task_id="create_schema",
        python_callable=_create_schema,
        doc_md="**Stage 0 — Schema Init.** Creates the `digital_wallet` star-schema "
               "tables in MariaDB **ColumnStore** (columnar warehouse) if absent.",
    )

    validate = PythonOperator(
        task_id="validate_data",
        python_callable=_validate,
        doc_md="**Stage 1 — Data Validation.** Reads the raw CSV with Apache Arrow "
               "and runs a Great Expectations suite. Writes a pass/fail summary to "
               "Redis (`pipeline:validation_result`). Fails the DAG if any "
               "expectation fails.",
    )

    etl = PythonOperator(
        task_id="etl_ingest",
        python_callable=_etl,
        doc_md="**Stage 2 — ETL → MariaDB ColumnStore.** Reads the CSV via Apache "
               "Arrow, decomposes it into a star schema (4 dims + fact), bulk-loads "
               "the columnar `fact_transaction`, and writes the ML-ready feature "
               "table to Redis (`pipeline:ml_features`) as Arrow IPC bytes.",
    )

    preprocess = PythonOperator(
        task_id="preprocess_features",
        python_callable=_preprocess,
        doc_md="**Stage 3 — EDA + Feature Engineering.** Reads `pipeline:ml_features` "
               "from Redis, runs EDA, fits a single standard scikit-learn "
               "ColumnTransformer (impute + scale + one-hot) on the train split, "
               "writes stratified 70/15/15 splits + preprocessor + label encoder + "
               "class weights back to Redis, and persists a RAW reference dataset "
               "for the monitoring service.",
    )

    train = PythonOperator(
        task_id="train_model",
        python_callable=_train,
        doc_md="**Stage 4 — Model Training + MLflow.** Reads the splits from Redis, "
               "trains LogisticRegression / RandomForest / XGBoost with balanced "
               "sample weights and a fast 3-fold CV grid, logs every model as a "
               "nested MLflow run (metrics + plots), and registers the best model "
               "(by validation macro-F1) in the MLflow Model Registry under alias "
               "`champion`.",
    )

    create_schema >> validate >> etl >> preprocess >> train
