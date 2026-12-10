#!/bin/bash
set -euo pipefail

host="${MARIADB_HOST:-mariadb-columnstore}"
port="${MARIADB_PORT:-3306}"

echo "[airflow-init] Waiting for MariaDB at ${host}:${port} ..."

for _ in $(seq 1 60); do
  if getent hosts "$host" >/dev/null 2>&1; then
    if python - <<PY >/dev/null 2>&1
import socket
socket.create_connection(("$host", int("$port")), timeout=2).close()
PY
    then
      echo "[airflow-init] MariaDB is reachable."
      break
    fi
  fi
  sleep 2
done

airflow db migrate

if airflow --help 2>/dev/null | grep -q "\busers\b"; then
  airflow users create \
    --username admin \
    --password admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@mlops.local || true
else
  echo "[airflow-init] 'airflow users' command not available; skipping admin creation."
fi

echo "Airflow initialised"