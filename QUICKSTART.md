# Quick Start (any Linux machine with Docker)

## Requirements

- Docker Engine 24+
- Docker Compose plugin 2.20+
- 4 GB+ RAM, ~10 GB free disk (first build downloads images)

## One command

```bash
unzip digital_wallet_mlops_pipeline.zip
cd digital_wallet_mlops_pipeline
chmod +x start.sh
./start.sh
```

Or without the helper script:

```bash
docker compose up -d --build
# then run pipeline once (see README.md)
```

`./start.sh` will:

1. Build and start all services
2. Fix Airflow DB init if needed
3. Run the full ML pipeline automatically if no model exists yet
4. Print service URLs and a sample `curl` test

**First run:** allow 20–40 minutes (image build + training).

## Options

| Command | What it does |
|---------|----------------|
| `./start.sh` | Start stack; train model only if missing |
| `./start.sh --services` | Start stack only (no training) |
| `./start.sh --pipeline` | Force full pipeline re-run |

## Stop

```bash
docker compose down
```

Remove all data (DB, models, MLflow):

```bash
docker compose down -v
```
