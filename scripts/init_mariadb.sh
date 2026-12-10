#!/bin/bash
# =============================================================
# init_mariadb.sh — Wait for MariaDB to be ready, then run DDL
# =============================================================
set -e

HOST="${MARIADB_HOST:-mariadb-columnstore}"
PORT="${MARIADB_PORT:-3306}"
USER="root"
: "${MARIADB_ROOT_PASSWORD:?MARIADB_ROOT_PASSWORD must be configured}"
: "${AIRFLOW_DB_USER:?AIRFLOW_DB_USER must be configured}"
: "${AIRFLOW_DB_PASS:?AIRFLOW_DB_PASS must be configured}"
: "${MARIADB_USER:?MARIADB_USER must be configured}"
: "${MARIADB_PASSWORD:?MARIADB_PASSWORD must be configured}"
PASSWORD="$MARIADB_ROOT_PASSWORD"

sql_literal() {
    local value="${1//\'/\'\'}"
    printf "'%s'" "$value"
}

echo "[init_mariadb] Waiting for MariaDB at ${HOST}:${PORT} ..."

# Poll until MariaDB accepts connections (up to 120 seconds)
for i in $(seq 1 120); do
    if mariadb -h "$HOST" -P "$PORT" -u "$USER" -p"$PASSWORD" -e "SELECT 1" &>/dev/null; then
        echo "[init_mariadb] MariaDB is ready."
        break
    fi
    echo "[init_mariadb] Attempt $i/120 — waiting 1s ..."
    sleep 1
done

# Create service users from local environment configuration.
mariadb -h "$HOST" -P "$PORT" -u "$USER" -p"$PASSWORD" -e "
CREATE USER IF NOT EXISTS $(sql_literal "$AIRFLOW_DB_USER")@'%' IDENTIFIED BY $(sql_literal "$AIRFLOW_DB_PASS");
ALTER USER $(sql_literal "$AIRFLOW_DB_USER")@'%' IDENTIFIED BY $(sql_literal "$AIRFLOW_DB_PASS");
GRANT ALL PRIVILEGES ON airflow_db.* TO $(sql_literal "$AIRFLOW_DB_USER")@'%';
CREATE USER IF NOT EXISTS $(sql_literal "$MARIADB_USER")@'%' IDENTIFIED BY $(sql_literal "$MARIADB_PASSWORD");
ALTER USER $(sql_literal "$MARIADB_USER")@'%' IDENTIFIED BY $(sql_literal "$MARIADB_PASSWORD");
GRANT ALL PRIVILEGES ON digital_wallet.* TO $(sql_literal "$MARIADB_USER")@'%';
FLUSH PRIVILEGES;"

# Execute schema DDL
echo "[init_mariadb] Running init_db.sql ..."
mariadb -h "$HOST" -P "$PORT" -u "$USER" -p"$PASSWORD" < /docker-entrypoint-initdb.d/init_db.sql

echo "[init_mariadb] ✓ Database schema initialised successfully."
