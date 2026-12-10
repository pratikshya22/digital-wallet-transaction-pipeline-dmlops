"""
validate_data.py — Data Validation with Great Expectations
==========================================================
Stage 1 of the Airflow pipeline.

Uses Great Expectations (ephemeral context — no GE project files needed)
to validate the raw CSV before any data enters the warehouse.

After validation the result summary is written to Redis so downstream
stages can check it, and a JSON report is saved to disk.
"""

import json
import logging
from pathlib import Path
from datetime import datetime

import pyarrow.csv as pv
import great_expectations as gx

from pipeline.config import (
    DATA_PATH,
    REPORTS_DIR,
    get_redis,
    redis_set_json,
)

logger = logging.getLogger(__name__)


def run_validation(csv_path: str = None) -> dict:
    """
    Validate the raw CSV with a Great Expectations suite.

    Returns a summary dict and writes:
      • REPORTS_DIR/data_validation_report.json  (full GE result)
      • Redis  pipeline:validation_result         (pass/fail summary)

    Raises ValueError if any expectation fails.
    """
    logger.info("═══ DATA VALIDATION START ═══")
    path = str(csv_path or DATA_PATH)

    # ── Load CSV via Apache Arrow ────────────────────────────
    logger.info("Reading %s with Apache Arrow ...", path)
    table = pv.read_csv(path)
    df = table.to_pandas()
    logger.info("Loaded %d rows × %d columns", *df.shape)

    # ── Build Great Expectations ephemeral context ───────────
    context = gx.get_context(mode="ephemeral")

    datasource = context.sources.add_pandas("raw_transactions_source")
    asset      = datasource.add_dataframe_asset("raw_transactions_asset")
    batch_req  = asset.build_batch_request(dataframe=df)

    suite = context.add_or_update_expectation_suite("digital_wallet_suite")

    validator = context.get_validator(
        batch_request=batch_req,
        expectation_suite_name="digital_wallet_suite",
    )

    # ── Define expectations ──────────────────────────────────

    # Column existence
    for col in [
        "transaction_id", "user_id", "merchant_id", "transaction_date",
        "product_category", "product_name", "merchant_name",
        "product_amount", "transaction_fee", "cashback", "loyalty_points",
        "payment_method", "transaction_status", "device_type", "location",
    ]:
        validator.expect_column_to_exist(col)

    # Table shape
    validator.expect_table_column_count_to_equal(16)
    validator.expect_table_row_count_to_be_between(min_value=100)

    # No nulls in key identity columns
    for col in ["transaction_id", "user_id", "merchant_id"]:
        validator.expect_column_values_to_not_be_null(col)

    # Unique transaction IDs
    validator.expect_column_values_to_be_unique("transaction_id")

    # Target domain check
    validator.expect_column_values_to_be_in_set(
        "transaction_status",
        value_set=["Successful", "Failed", "Pending"],
    )

    # Payment method domain
    validator.expect_column_values_to_be_in_set(
        "payment_method",
        value_set=["UPI", "Debit Card", "Credit Card", "Net Banking", "Wallet", "Wallet Balance", "Bank Transfer"],
    )

    # Device type domain
    validator.expect_column_values_to_be_in_set(
        "device_type",
        value_set=["iOS", "Android", "Web"],
    )

    # Numeric ranges
    validator.expect_column_values_to_be_between(
        "product_amount", min_value=0, strictly=True
    )
    validator.expect_column_values_to_be_between(
        "transaction_fee", min_value=0
    )
    validator.expect_column_values_to_be_between(
        "cashback", min_value=0
    )
    validator.expect_column_values_to_be_between(
        "loyalty_points", min_value=0
    )

    # Numeric type checks
    for col in ["product_amount", "transaction_fee", "cashback"]:
        validator.expect_column_values_to_be_of_type(col, "float")

    # No nulls in numeric measures
    for col in ["product_amount", "transaction_fee", "cashback", "loyalty_points"]:
        validator.expect_column_values_to_not_be_null(col)

    # ── Run validation ───────────────────────────────────────
    validator.save_expectation_suite(discard_failed_expectations=False)
    ge_result = validator.validate()

    # ── Parse results ────────────────────────────────────────
    stats = ge_result["statistics"]
    all_passed = ge_result["success"]
    n_evaluated = stats.get("evaluated_expectations", 0)
    n_successful = stats.get("successful_expectations", 0)
    n_failed = stats.get("unsuccessful_expectations", 0)

    summary = {
        "validation_time": str(datetime.utcnow()),
        "dataset":            path,
        "row_count":          len(df),
        "column_count":       len(df.columns),
        "all_passed":         all_passed,
        "total_expectations": n_evaluated,
        "passed":             n_successful,
        "failed":             n_failed,
    }

    # ── Write JSON report to disk ────────────────────────────
    report_path = REPORTS_DIR / "data_validation_report.json"
    with open(report_path, "w") as fh:
        json.dump(
            {**summary, "ge_result": ge_result.to_json_dict()},
            fh,
            indent=2,
            default=str,
        )
    logger.info("Validation report saved → %s", report_path)

    # ── Write summary to Redis for downstream tasks ──────────
    r = get_redis()
    redis_set_json(r, "validation_result", summary)
    logger.info("Validation summary written to Redis (pipeline:validation_result)")

    status = "PASSED ✓" if all_passed else "FAILED ✗"
    logger.info(
        "═══ DATA VALIDATION %s  (%d/%d expectations) ═══",
        status, n_successful, n_evaluated,
    )

    if not all_passed:
        raise ValueError(
            f"Data validation failed: {n_failed}/{n_evaluated} expectations did not pass. "
            f"See {report_path}"
        )

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_validation()
