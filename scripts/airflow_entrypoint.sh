#!/bin/bash
# =============================================================
# airflow_entrypoint.sh — Airflow All-in-One Container Init
# =============================================================
# Runs inside the 'airflow' Docker container.
# 1. Waits for MariaDB to be ready (airflow_db)
# 2. Migrates / initialises the Airflow metadata database
# 3. Creates the admin user (idempotent)
# 4. Starts the Airflow scheduler in the background
# 5. Starts the Airflow webserver in the foreground (PID 1)
# =============================================================

set -euo pipefail

log() { echo "[$(date '+%H:%M:%S')] $*"; }

: "${AIRFLOW_DB_USER:?AIRFLOW_DB_USER must be configured}"
: "${AIRFLOW_DB_PASS:?AIRFLOW_DB_PASS must be configured}"
: "${AIRFLOW_ADMIN_USER:?AIRFLOW_ADMIN_USER must be configured}"
: "${AIRFLOW_ADMIN_PASSWORD:?AIRFLOW_ADMIN_PASSWORD must be configured}"
: "${AIRFLOW_ADMIN_EMAIL:?AIRFLOW_ADMIN_EMAIL must be configured}"

# ── 1. Wait for MariaDB ────────────────────────────────────
log "Waiting for MariaDB at ${MARIADB_HOST}:${MARIADB_PORT} ..."
until mysql \
    -h "${MARIADB_HOST:-mariadb}" \
    -u "${AIRFLOW_DB_USER}" \
    -p"${AIRFLOW_DB_PASS}" \
    airflow_db \
    -e "SELECT 1" > /dev/null 2>&1; do
    log "  MariaDB not ready — retrying in 5s ..."
    sleep 5
done
log "MariaDB is ready."

# ── 2. Initialise / migrate Airflow metadata DB ────────────
log "Running: airflow db migrate ..."
airflow db migrate

# ── 3. Create admin user (idempotent — ignore if exists) ───
log "Creating Airflow admin user ..."
airflow users create \
    --username "${AIRFLOW_ADMIN_USER}" \
    --password "${AIRFLOW_ADMIN_PASSWORD}" \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email "${AIRFLOW_ADMIN_EMAIL}" \
    2>/dev/null || log "Admin user already exists — skipping."

# ── 4. Start scheduler in background ──────────────────────
log "Starting Airflow scheduler (background) ..."
airflow scheduler &
SCHEDULER_PID=$!
log "Scheduler PID: ${SCHEDULER_PID}"

# ── 5. Start webserver (foreground — keeps container alive) ─
log "Starting Airflow webserver on port 8080 ..."
exec airflow webserver --port 8080
