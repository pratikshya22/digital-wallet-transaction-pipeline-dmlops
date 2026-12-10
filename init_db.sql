-- =============================================================
-- Digital Wallet MLOps Pipeline — Database Initialisation
-- =============================================================
-- Storage strategy (hybrid model — industry best practice):
--   • fact_transaction  → ENGINE=ColumnStore  (columnar OLAP; full
--                         table scans, aggregations, ML feature reads)
--   • dim_* / staging   → ENGINE=InnoDB       (fast point lookups,
--                         referential integrity, Airflow metadata)
-- =============================================================

-- ── Databases ──────────────────────────────────────────────
CREATE DATABASE IF NOT EXISTS digital_wallet
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

-- Airflow metadata uses InnoDB exclusively (FK + transaction support)
CREATE DATABASE IF NOT EXISTS airflow_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

-- Database users and privileges are provisioned by scripts/init_mariadb.sh
-- from local environment variables.

-- ═══════════════════════════════════════════════════════════
-- Star Schema — digital_wallet database
-- ═══════════════════════════════════════════════════════════
USE digital_wallet;

-- ── Dimension: User ────────────────────────────────────────
-- Small lookup table — InnoDB for fast keyed reads
CREATE TABLE IF NOT EXISTS dim_user (
    user_id       VARCHAR(20)  NOT NULL,
    device_type   VARCHAR(20),
    location      VARCHAR(50),
    PRIMARY KEY (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── Dimension: Merchant ────────────────────────────────────
CREATE TABLE IF NOT EXISTS dim_merchant (
    merchant_id    VARCHAR(20)  NOT NULL,
    merchant_name  VARCHAR(100),
    PRIMARY KEY (merchant_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── Dimension: Product ─────────────────────────────────────
-- Surrogate key: no natural product ID in source CSV
CREATE TABLE IF NOT EXISTS dim_product (
    product_id        INT          NOT NULL AUTO_INCREMENT,
    product_category  VARCHAR(100),
    product_name      VARCHAR(200),
    PRIMARY KEY (product_id),
    UNIQUE KEY uq_product (product_category, product_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── Dimension: Date ────────────────────────────────────────
-- Pre-computed temporal attributes used by ML feature pipeline
CREATE TABLE IF NOT EXISTS dim_date (
    date_id      INT       NOT NULL,
    full_date    DATE      NOT NULL,
    day_of_week  TINYINT,
    month        TINYINT,
    quarter      TINYINT,
    year         SMALLINT,
    PRIMARY KEY (date_id),
    UNIQUE KEY uq_date (full_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── Fact: Transaction (ColumnStore) ────────────────────────
-- Central analytical table — stored columnar for:
--   • Full-table aggregation queries (BI / reporting)
--   • Feature extraction JOIN scans (ML pipeline)
-- ColumnStore does not support PK/FK — referential integrity
-- is enforced in the ETL layer (Python).
CREATE TABLE IF NOT EXISTS fact_transaction (
    transaction_id      VARCHAR(50),
    user_id             VARCHAR(20),
    merchant_id         VARCHAR(20),
    product_id          INT,
    date_id             INT,
    product_amount      DECIMAL(12,2),
    transaction_fee     DECIMAL(10,2),
    cashback            DECIMAL(10,2),
    loyalty_points      INT,
    payment_method      VARCHAR(30),
    transaction_status  VARCHAR(20)
) ENGINE=ColumnStore DEFAULT CHARSET=utf8mb4;

-- ── Staging: Raw CSV load ──────────────────────────────────
-- InnoDB staging area for initial bulk ingest before star-schema
-- decomposition.  Great Expectations runs against this table.
CREATE TABLE IF NOT EXISTS staging_transactions (
    idx                 INT,
    transaction_id      VARCHAR(50),
    user_id             VARCHAR(20),
    transaction_date    VARCHAR(30),
    product_category    VARCHAR(100),
    product_name        VARCHAR(200),
    merchant_name       VARCHAR(100),
    product_amount      DECIMAL(12,2),
    transaction_fee     DECIMAL(10,2),
    cashback            DECIMAL(10,2),
    loyalty_points      INT,
    payment_method      VARCHAR(30),
    transaction_status  VARCHAR(20),
    merchant_id         VARCHAR(20),
    device_type         VARCHAR(20),
    location            VARCHAR(50)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
