# Digital Wallet MLOps Pipeline

A fully Dockerized, end-to-end MLOps pipeline for the **Digital Wallet Transactions** dataset, implementing all five pipeline stages:

1. **Data Ingestion** — ETL from CSV into MariaDB star schema via Apache Arrow
2. **Data Preprocessing** — Feature engineering, encoding, scaling with scikit-learn
3. **Model Development** — LR / RF / XGBoost with MLflow tracking
4. **Model Deployment** — FastAPI REST API for real-time predictions
5. **Model Monitoring** — Evidently AI drift detection with auto-retrain

### Tech Stack

| Layer | Tool |
|---|---|
| Containerization | Docker + Docker Compose |
| Orchestration | Apache Airflow + Redis |
| Data Storage | MariaDB (Star Schema) |
| ETL | Python / pandas / Apache Arrow / SQLAlchemy |
| Data Validation | Great Expectations |
| ML Training | scikit-learn, XGBoost, MLflow |
| Model Serving | FastAPI + Pydantic |
| Monitoring | Evidently AI |
| Environment | Conda |
| Notebooks | Jupyter |

---

## Dataset

Download the [Digital Wallet Transactions dataset from Kaggle](https://www.kaggle.com/datasets/harunrai/digital-wallet-transactions), then place the CSV in the project root as `digital_wallet_transactions.csv`. The dataset file is not tracked in this repository; the pipeline expects it at that path.

Copy `.env.example` to `.env` and set strong local credentials and keys before starting the services. The `.env` file is ignored by Git.

## Quick Start (Ubuntu VM)

**Portable zip / one command:** unzip the project, then run `./start.sh` (see [QUICKSTART.md](QUICKSTART.md)). To create the zip: `./scripts/create_zip.sh`.

### Prerequisites
- Docker Engine ≥ 24.0
- Docker Compose ≥ 2.20
- At least 4 GB RAM

### 1. Install Docker (if not installed)
```bash
# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker

# Install Docker Compose plugin
sudo apt-get install -y docker-compose-plugin
```

### 2. Clone/Copy project and start services
```bash
cd /path/to/project

# Build and start all services
docker compose build
docker compose up -d

# Check all services are running
docker compose ps
```


### 3. Run the pipeline

**Option A: Via Airflow UI**
1. Open http://localhost:8080
2. Find `digital_wallet_mlops_pipeline` DAG
3. Toggle it ON and trigger manually

**Option B: Run pipeline stages manually** (all stages run in the `airflow` container)
```bash
docker compose exec airflow python -m pipeline.schema          # create star schema
docker compose exec airflow python -m pipeline.validate_data   # Great Expectations
docker compose exec airflow python -m pipeline.etl             # ETL → ColumnStore + Redis
docker compose exec airflow python -m pipeline.preprocessing   # EDA + feature engineering
docker compose exec airflow python -m pipeline.train           # train + MLflow registry
```

**Monitoring (separate, always-on — NOT a DAG task):**
```bash
# one-off cycle
docker compose exec monitor python -m pipeline.monitor
# the 'monitor' service already runs it continuously: python -m pipeline.monitor --loop
# reports: data_drift_report.html, data_quality_report.html, monitoring_result.json
```

### 5. Test the prediction API
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "product_amount": 1525.39,
    "transaction_fee": 36.69,
    "cashback": 19.19,
    "loyalty_points": 186,
    "payment_method": "Debit Card",
    "device_type": "iOS",
    "product_category": "Rent Payment",
    "location": "Urban",
    "day_of_week": 5,
    "month": 8,
    "quarter": 3
  }'
```

### 6. Stop services
```bash
docker compose down

# To also remove volumes (all data):
docker compose down -v
```

---

## Project Structure

```
├── docker-compose.yml          # All services orchestration
├── Dockerfile.pipeline         # Airflow + Pipeline image
├── Dockerfile.api              # FastAPI image
├── Dockerfile.jupyter          # Jupyter image
├── .env.example                # Safe template for local environment variables
├── .env                        # Local environment variables (not tracked)
├── .gitattributes              # LF line endings for Linux containers
├── .dockerignore               # Exclude non-essential files from builds
├── conda_env.yml               # Conda environment
├── requirements.txt            # Python dependencies
├── init_db.sql                 # Star schema DDL
├── digital_wallet_transactions.csv  # Download separately; not tracked
│
├── dags/
│   └── mlops_pipeline_dag.py   # Airflow DAG
│
├── pipeline/
│   ├── __init__.py             # Package init
│   ├── config.py               # Shared configuration
│   ├── etl.py                  # Extract → Transform → Load
│   ├── validate_data.py        # Great Expectations validation
│   ├── preprocessing.py        # Feature engineering
│   ├── train.py                # Model training + MLflow
│   └── monitor.py              # Evidently AI drift detection
│
├── api/
│   ├── main.py                 # FastAPI serving app
│   ├── schemas.py              # Pydantic models
│   └── requirements.txt        # API-specific dependencies
│
├── notebooks/
│   └── ad_hoc_analysis.ipynb   # Jupyter analysis notebook
│
├── reports/                    # Generated validation & monitoring reports
│   └── .gitkeep
│
└── scripts/
    └── init_mariadb.sh         # DB initialisation script
```

## Star Schema

```
dim_user ──┐
dim_merchant──┤
dim_product ──┼── fact_transaction
dim_date ──┘
```

## Pipeline DAG (Airflow) — training only

```
create_schema → validate_data → etl_ingest → preprocess_features → train_model
  ColumnStore     Great Exp.     Apache Arrow      Redis bus           MLflow
  star schema    (raw CSV)     + ColumnStore     (Arrow IPC splits)   + registry
```

**Monitoring is NOT part of this DAG.** Drift/quality monitoring is an ongoing
activity that spans the *entire* system lifecycle, not just the training stage.
It therefore runs as its own always-on service (`drift-monitor`,
`python -m pipeline.monitor --loop`) — never as an Airflow task.

### Storage & data-transfer design
- **MariaDB ColumnStore** is the **columnar data warehouse** (star schema, OLAP) —
  no row-store / generic SQL engine is used for analytics.
- **Redis** is the **intermediate data-storage bus** between Airflow stages: each
  stage reads its inputs from Redis and writes outputs back as Arrow IPC / JSON.

---

## Troubleshooting

### MariaDB not starting
```bash
# Check MariaDB logs
docker compose logs mariadb

# If the health check fails, wait longer (first ColumnStore start can take ~90s)
docker compose up -d && sleep 90 && docker compose ps
```

### Airflow (single all-in-one container)
```bash
# Check logs / restart the all-in-one Airflow service
docker compose logs airflow
docker compose restart airflow
```

### "Model not loaded" on FastAPI /predict
The model must be trained first. Run the full pipeline via Airflow or manually:
```bash
docker compose exec airflow python -m pipeline.validate_data
docker compose exec airflow python -m pipeline.etl
docker compose exec airflow python -m pipeline.preprocessing
docker compose exec airflow python -m pipeline.train

# Then restart FastAPI to pick up the newly registered champion model
docker compose restart fastapi
```

### Evidently monitoring shows "scipy KS fallback"
The monitor process imports its code at startup, so after editing `pipeline/monitor.py`
restart the service to pick up changes:
```bash
docker compose restart monitor
docker logs --tail 20 drift-monitor   # should show monitoring_engine: evidently_ai
```

### Port conflicts
If ports 3306, 5000, 6379, 8000, 8080, or 8888 are in use:
```bash
# Find what's using a port
sudo lsof -i :8080

# Or change ports in docker-compose.yml, e.g.:
# ports:
#   - "8081:8080"  # Map to different host port
```

### Rebuilding from scratch
```bash
# Stop everything and remove all data
docker compose down -v

# Remove built images
docker compose down --rmi all

# Rebuild and start fresh
docker compose build --no-cache
docker compose up -d
```

### Verifying each service
```bash
# MariaDB ColumnStore — check star schema exists
docker compose exec mariadb mariadb -u "username" -p"password" \
  -e "USE digital_wallet; SHOW TABLES;"

# Redis bus — check connection
docker compose exec redis redis-cli ping

# MLflow — check API
curl http://localhost:5000/api/2.0/mlflow/experiments/list

# Airflow — check DAG exists (authenticate with the user configured in .env)
curl http://localhost:8080/api/v1/dags/digital_wallet_mlops_pipeline

# FastAPI — health check
curl http://localhost:8000/health

# Jupyter — open http://localhost:8888 in a browser
```

---
