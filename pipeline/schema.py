"""
schema.py — Create digital_wallet DB + star schema tables in MariaDB ColumnStore
Idempotent: safe to call on every DAG run / container restart.
ColumnStore does NOT support indexes or PRIMARY KEY constraints.
"""
from sqlalchemy import create_engine, text
from pipeline.config import MARIADB_URI
import logging

logger = logging.getLogger(__name__)

# ── DDL list — ALL tables defined here, no post-module appends ────────────────
DDL = [
    """
    CREATE TABLE IF NOT EXISTS `dim_user` (
        `user_id`     VARCHAR(64),
        `device_type` VARCHAR(64),
        `location`    VARCHAR(128)
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS `dim_merchant` (
        `merchant_id`   VARCHAR(64),
        `merchant_name` VARCHAR(128)
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS `dim_product` (
        `product_id`       INT,
        `product_category` VARCHAR(128),
        `product_name`     VARCHAR(128)
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS `dim_date` (
        `date_id`     INT,
        `full_date`   DATE,
        `day_of_week` TINYINT,
        `month`       TINYINT,
        `quarter`     TINYINT,
        `year`        SMALLINT
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS `fact_transaction` (
        `transaction_id`     VARCHAR(64),
        `user_id`            VARCHAR(64),
        `merchant_id`        VARCHAR(64),
        `product_id`         INT,
        `date_id`            INT,
        `product_amount`     DECIMAL(12,2),
        `transaction_fee`    DECIMAL(10,4),
        `cashback`           DECIMAL(10,4),
        `loyalty_points`     INT,
        `payment_method`     VARCHAR(64),
        `transaction_status` VARCHAR(64)
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS `staging_transactions` (
        `idx`                INT,
        `transaction_id`     VARCHAR(64),
        `user_id`            VARCHAR(64),
        `transaction_date`   VARCHAR(32),
        `product_category`   VARCHAR(128),
        `product_name`       VARCHAR(128),
        `merchant_name`      VARCHAR(128),
        `product_amount`     DECIMAL(12,2),
        `transaction_fee`    DECIMAL(10,4),
        `cashback`           DECIMAL(10,4),
        `loyalty_points`     INT,
        `payment_method`     VARCHAR(64),
        `transaction_status` VARCHAR(64),
        `merchant_id`        VARCHAR(64),
        `device_type`        VARCHAR(64),
        `location`           VARCHAR(128)
    ) ENGINE=Columnstore DEFAULT CHARSET=utf8mb4
    """,
]


def create_schema():
    # ── Step 1: connect without a database to CREATE DATABASE IF NOT EXISTS ──
    # MARIADB_URI is expected to be e.g. "mysql+pymysql://user:pass@host:port/digital_wallet"
    # Strip the database name so we can connect to the server root first.
    root_uri = MARIADB_URI.rsplit("/", 1)[0]  # everything before the last "/"

    root_engine = create_engine(root_uri, echo=False)
    with root_engine.begin() as conn:
        conn.execute(text(
            "CREATE DATABASE IF NOT EXISTS `digital_wallet` "
            "DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        ))
        logger.info("Database digital_wallet ensured")
    root_engine.dispose()

    # ── Step 2: connect to digital_wallet and create tables ──────────────────
    engine = create_engine(MARIADB_URI, echo=False)
    with engine.begin() as conn:
        for ddl in DDL:
            conn.execute(text(ddl))
        logger.info("All %d tables created/verified OK", len(DDL))
    engine.dispose()
    logger.info("Schema init complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_schema()
