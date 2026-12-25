"""Split Pandera validation: strict camera demo vs. unblocked pipeline gate + post-clean check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from configs.settings import load_params
from telco_churn.contracts.features import ALLOWED_CATEGORIES


def _base_feature_columns() -> dict[str, pa.Column]:
    # Shared column rules reused by strict raw, pipeline raw, and post-clean schemas
    cols: dict[str, pa.Column] = {
        "tenure": pa.Column(int, checks=pa.Check.ge(0), nullable=False, coerce=True),
        "MonthlyCharges": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False, coerce=True),
        "SeniorCitizen": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False, coerce=True),
    }
    for col, allowed in ALLOWED_CATEGORIES.items():
        cols[col] = pa.Column(str, checks=pa.Check.isin(allowed), nullable=False)
    return cols


def build_raw_strict_schema() -> pa.DataFrameSchema:
    """Strict raw schema: catches the real ~11 whitespace TotalCharges rows on camera."""
    columns = {
        "customerID": pa.Column(str, unique=True, nullable=False),
        **_base_feature_columns(),
        "TotalCharges": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False, coerce=True),
        "Churn": pa.Column(str, checks=pa.Check.isin(["Yes", "No"]), nullable=False),
    }
    return pa.DataFrameSchema(columns=columns, coerce=False)


def _check_total_charges_pipeline_rule(df: pd.DataFrame) -> bool:
    """Allow blank TotalCharges ONLY when tenure == 0; reject blanks when tenure > 0 or invalid."""
    raw_tc = df["TotalCharges"].astype("string").str.strip()
    is_blank = raw_tc.isna() | (raw_tc == "")

    # Fail if any active customer (tenure > 0) is missing TotalCharges
    if bool((is_blank & (df["tenure"] > 0)).any()):
        return False

    # Every non-blank TotalCharges value must parse to a non-negative float
    non_blank = raw_tc[~is_blank]
    parsed = pd.to_numeric(non_blank, errors="coerce")
    return not bool(parsed.isna().any() or (parsed < 0.0).any())


def build_raw_pipeline_schema() -> pa.DataFrameSchema:
    """Pipeline raw schema: permits blank TotalCharges solely for tenure == 0 new signups."""
    columns = {
        "customerID": pa.Column(str, unique=True, nullable=False),
        **_base_feature_columns(),
        "TotalCharges": pa.Column(object, nullable=True),
        "Churn": pa.Column(str, checks=pa.Check.isin(["Yes", "No"]), nullable=False),
    }
    return pa.DataFrameSchema(
        columns=columns,
        checks=pa.Check(
            _check_total_charges_pipeline_rule,
            name="blank_total_charges_only_when_tenure_zero",
            error="Blank TotalCharges found for tenure > 0, or non-numeric/negative TotalCharges.",
        ),
    )


def build_clean_schema() -> pa.DataFrameSchema:
    """Strict post-clean Pandera gate: zero nulls across 9 features, audit col, and target."""
    columns = {
        **_base_feature_columns(),
        "TotalCharges": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False, coerce=True),
        "Churn": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False, coerce=True),
    }
    return pa.DataFrameSchema(columns=columns, strict=True)


def validate_raw_df(df: pd.DataFrame, mode: Literal["strict", "pipeline"]) -> pd.DataFrame:
    """Validate raw dataframe in strict (demo) or pipeline mode."""
    # lazy=True collects all failing rows/checks at once instead of stopping at the first error
    schema = build_raw_strict_schema() if mode == "strict" else build_raw_pipeline_schema()
    return schema.validate(df, lazy=True)


def validate_clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate post-clean dataframe strictly (zero nulls, exact schema)."""
    return build_clean_schema().validate(df, lazy=True)


def summarize_failures(df: pd.DataFrame, exc: SchemaErrors) -> pd.DataFrame:
    """Turn Pandera's raw failure list into a short table: one line per bad row.

    Pandera can report the same bad row several times (once per failed check), so we
    collapse it to unique rows and show customerID plus the failing column(s).
    """
    failures = exc.failure_cases
    bad_cols = sorted(c for c in failures["column"].dropna().unique() if c in df.columns)
    bad_rows = sorted(failures["index"].dropna().unique())
    if len(bad_rows) == 0:
        # Whole-table checks (no single row to blame): just show Pandera's own summary
        return failures[["column", "check", "failure_case"]]

    preview = df.loc[bad_rows, ["customerID", "tenure", *bad_cols]].copy()
    # repr() makes invisible values visible, e.g. a blank " " prints as ' '
    for col in bad_cols:
        preview[col] = preview[col].map(repr)
    return preview


def run_validation(raw_path: Path, mode: Literal["strict", "pipeline"]) -> bool:
    """Load raw CSV and run requested validation mode, printing a camera-readable summary."""
    df = pd.read_csv(raw_path, keep_default_na=True)
    try:
        validate_raw_df(df, mode=mode)
    except SchemaErrors as exc:
        summary = summarize_failures(df, exc)
        print(f"[validate:{mode}] FAILED on {raw_path}: {len(summary)} bad row(s)")
        print(summary.head(15).to_string())
        return False

    print(f"[validate:{mode}] PASSED ({len(df):,} rows validated cleanly).")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw Telco Churn CSV with Pandera.")
    parser.add_argument("--mode", choices=["strict", "pipeline"], required=True)
    args = parser.parse_args()

    params = load_params()
    ok = run_validation(params.data.raw_path, mode=args.mode)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
