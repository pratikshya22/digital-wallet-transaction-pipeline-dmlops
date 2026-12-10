# pipeline package
"""
Digital Wallet Transactions MLOps Pipeline
-------------------------------------------
This package implements a full MLOps pipeline:
  - ETL ingestion into MariaDB ColumnStore star schema
  - Data validation with Great Expectations
  - Data preprocessing (encoding, scaling, feature engineering)
  - Model training with MLflow tracking
  - Model monitoring with Evidently AI
"""
