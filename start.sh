#!/usr/bin/env bash
# One-command launcher for the Digital Wallet MLOps stack.
# Usage:
#   ./start.sh              # build + start services, run the pipeline if no model yet
#   ./start.sh --services   # only start the stack (skip running the pipeline)
#   ./start.sh --pipeline   # force a full pipeline re-run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SKIP_PIPELINE=0
FORCE_PIPELINE=0
for arg in "$@"; do
  case "$arg" in
    --services) SKIP_PIPELINE=1 ;;
    --pipeline) FORCE_PIPELINE=1 ;;
    -h|--help) echo "Usage: ./start.sh [--services | --pipeline]"; exit 0 ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

command -v docker >/dev/null 2>&1 || { echo "ERROR: Docker not installed."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "ERROR: 'docker compose' plugin missing."; exit 1; }

echo "==> Building and starting containers (first build can take 10-20 min)..."
docker compose up -d --build

echo "==> Waiting for MariaDB ColumnStore + MLflow to become healthy..."
for _ in $(seq 1 120); do
  mdb=$(docker compose ps mariadb 2>/dev/null | grep -c "healthy" || true)
  mlf=$(docker compose ps mlflow  2>/dev/null | grep -c "healthy" || true)
  [ "$mdb" -ge 1 ] && [ "$mlf" -ge 1 ] && break
  sleep 3
done

echo "==> Waiting for the Airflow webserver..."
for _ in $(seq 1 60); do
  curl -fsS -o /dev/null http://localhost:8080/health 2>/dev/null && break
  sleep 3
done

model_ready() { docker compose exec -T fastapi test -f /app/models/best_model.pkl 2>/dev/null; }

run_pipeline() {
  echo "==> Running the training pipeline (schema -> validate -> ETL -> preprocess -> train)..."
  docker compose exec -T airflow bash -lc '
    set -e
    python -m pipeline.schema
    python -m pipeline.validate_data
    python -m pipeline.etl
    python -m pipeline.preprocessing
    python -m pipeline.train
  '
  echo "==> Restarting FastAPI to load the freshly registered champion model..."
  docker compose restart fastapi
}

if [ "$SKIP_PIPELINE" -eq 0 ]; then
  if [ "$FORCE_PIPELINE" -eq 1 ] || ! model_ready; then
    run_pipeline
  else
    echo "==> Model already present; skipping (use ./start.sh --pipeline to retrain)."
  fi
fi

echo ""
echo "=============================================="
echo "  Digital Wallet MLOps — stack is running"
echo "=============================================="
docker compose ps
cat <<'INFO'

  Airflow :  http://localhost:8080   (admin / admin)   — TRAINING DAG
  MLflow  :  http://localhost:5000                     — experiments + registry
  FastAPI :  http://localhost:8000/docs                — model serving
  Jupyter :  http://localhost:8888   (token: mlops2024)
  Monitor :  standalone 'drift-monitor' container (Evidently, every 5 min)
             reports in the reports-store volume / reports/ dir

  Test a prediction:
  curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
    -d '{"product_amount":1525.39,"transaction_fee":36.69,"cashback":19.19,"loyalty_points":186,"payment_method":"Debit Card","device_type":"iOS","product_category":"Rent Payment","location":"Urban","day_of_week":5,"month":8,"quarter":3}'

  Stop: docker compose down     (add -v to also wipe data volumes)
INFO
