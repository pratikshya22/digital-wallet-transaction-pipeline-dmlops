#!/usr/bin/env bash
set -euo pipefail

echo "Pipeline runner starting — waiting for dependencies..."

# wait for MariaDB
until nc -z mariadb-columnstore 3306; do
  echo "Waiting for MariaDB..."
  sleep 2
done

# wait for MLflow health endpoint
until curl -fsS http://mlflow:5000/health >/dev/null 2>&1; do
  echo "Waiting for MLflow..."
  sleep 2
done

# give Airflow scheduler a moment to pick up DAGs
echo "Waiting a few seconds for Airflow scheduler to stabilize..."
sleep 5

set -x

echo "Running data validation"
python -m pipeline.validate_data

echo "Running ETL"
python -m pipeline.etl

echo "Running preprocessing"
python -m pipeline.preprocessing

echo "Running training"
python -m pipeline.train

echo "Running monitoring"
python -m pipeline.monitor

echo "Pipeline runner finished."