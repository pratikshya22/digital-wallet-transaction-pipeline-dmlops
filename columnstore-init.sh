#!/bin/bash
set -u

: "${CMAPI_KEY:?CMAPI_KEY must be configured}"
: "${MARIADB_ROOT_PASSWORD:?MARIADB_ROOT_PASSWORD must be configured}"
: "${MARIADB_USER:?MARIADB_USER must be configured}"
: "${MARIADB_PASSWORD:?MARIADB_PASSWORD must be configured}"
: "${AIRFLOW_DB_USER:?AIRFLOW_DB_USER must be configured}"
: "${AIRFLOW_DB_PASS:?AIRFLOW_DB_PASS must be configured}"

sql_literal() {
    local value="${1//\'/\'\'}"
    printf "'%s'" "$value"
}

ROOT_PASSWORD_SQL=$(sql_literal "$MARIADB_ROOT_PASSWORD")
MARIADB_USER_SQL=$(sql_literal "$MARIADB_USER")
MARIADB_PASSWORD_SQL=$(sql_literal "$MARIADB_PASSWORD")
AIRFLOW_USER_SQL=$(sql_literal "$AIRFLOW_DB_USER")
AIRFLOW_PASSWORD_SQL=$(sql_literal "$AIRFLOW_DB_PASS")

echo "[cs-init] Starting entrypoint..."
/docker-entrypoint.sh start-services 2>&1 | tee /tmp/entrypoint.log &
ENTRYPOINT_PID=$!

echo "[cs-init] Waiting for CMAPI..."
for i in $(seq 1 90); do
    STATUS=$(curl -s -k https://127.0.0.1:8640/cmapi/0.4.0/cluster/status \
        -H "x-api-key: ${CMAPI_KEY}" 2>/dev/null)
    if echo "${STATUS}" | grep -q 'num_nodes'; then
        echo "[cs-init] CMAPI ready at attempt ${i}: ${STATUS}"
        break
    fi
    sleep 3
done

echo "[cs-init] Adding node..."
curl -s -k -X PUT https://127.0.0.1:8640/cmapi/0.4.0/cluster/node \
    -H "x-api-key: ${CMAPI_KEY}" \
    -H 'Content-Type: application/json' \
    -d '{"timeout": 60, "node": "127.0.0.1"}' && echo ""

sleep 10

echo "[cs-init] Starting cluster..."
curl -s -k -X PUT https://127.0.0.1:8640/cmapi/0.4.0/cluster/start \
    -H "x-api-key: ${CMAPI_KEY}" \
    -H 'Content-Type: application/json' \
    -d '{"timeout": 120}' && echo ""

sleep 20
echo "[cs-init] Health:"
mcs-health || true

# Bootstrap only once
BFLAG='/var/lib/mysql/.bootstrap-done'
if [[ ! -e "${BFLAG}" ]]; then
    echo "[cs-init] Bootstrapping..."
    sleep 5
    mariadb --socket=/var/lib/mysql/mysql.sock -e "
      UNINSTALL PLUGIN IF EXISTS cracklib_password_check;
      ALTER USER 'root'@'localhost' IDENTIFIED VIA mysql_native_password USING PASSWORD(${ROOT_PASSWORD_SQL});
      GRANT ALL PRIVILEGES ON *.* TO 'root'@'%' IDENTIFIED BY ${ROOT_PASSWORD_SQL} WITH GRANT OPTION;
      CREATE DATABASE IF NOT EXISTS digital_wallet CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
      CREATE DATABASE IF NOT EXISTS airflow_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
      CREATE USER IF NOT EXISTS ${MARIADB_USER_SQL}@'%' IDENTIFIED BY ${MARIADB_PASSWORD_SQL};
      ALTER USER ${MARIADB_USER_SQL}@'%' IDENTIFIED BY ${MARIADB_PASSWORD_SQL};
      GRANT ALL PRIVILEGES ON digital_wallet.* TO ${MARIADB_USER_SQL}@'%';
      CREATE USER IF NOT EXISTS ${AIRFLOW_USER_SQL}@'%' IDENTIFIED BY ${AIRFLOW_PASSWORD_SQL};
      ALTER USER ${AIRFLOW_USER_SQL}@'%' IDENTIFIED BY ${AIRFLOW_PASSWORD_SQL};
      GRANT ALL PRIVILEGES ON airflow_db.* TO ${AIRFLOW_USER_SQL}@'%';
      FLUSH PRIVILEGES;
    " && touch "${BFLAG}" && echo "[cs-init] Bootstrap complete"
fi

echo "[cs-init] Init done, keeping container alive..."
wait $ENTRYPOINT_PID
