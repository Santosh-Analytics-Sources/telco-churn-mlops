"""Clean raw Telco Churn CSV -> telco_clean.parquet with strict post-clean Pandera gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from configs.settings import ParamsConfig, load_params
from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.data.validate import validate_clean_df


def clean_dataframe(df: pd.DataFrame, params: ParamsConfig) -> pd.DataFrame:
    """Coerce blank TotalCharges for tenure == 0, encode target, drop IDs, and validate strictly."""
    cleaned = df.copy()

    # Strip stray whitespace on string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    # Safely coerce blank TotalCharges -> 0.0 ONLY where tenure == 0
    tc_raw = cleaned["TotalCharges"].astype("string")
    is_blank = tc_raw.isna() | (tc_raw == "")
    blank_nonzero_tenure = is_blank & (cleaned["tenure"] > 0)
    if bool(blank_nonzero_tenure.any()):
        raise ValueError(
            f"Refusing to coerce {int(blank_nonzero_tenure.sum())} blank TotalCharges rows "
            "with tenure > 0."
        )

    # Preserve historical TotalCharges for active rows; coerce only tenure==0 blanks to 0.0
    cleaned.loc[is_blank & (cleaned["tenure"] == 0), "TotalCharges"] = "0.0"
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="raise").astype(float)
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)

    target_col = params.data.target_col
    cleaned[target_col] = (cleaned[target_col] == params.data.positive_label).astype(int)

    # Drop IDs / unused demographics; keep canonical 9 features + audit_cols + target
    keep_cols = [*ALL_FEATURES, *params.data.audit_cols, target_col]
    cleaned = cleaned.drop(columns=params.data.drop_cols, errors="ignore")[keep_cols]

    # Convert nullable pandas string dtype back to standard object/str for Parquet & sklearn parity
    for col in params.features.categorical_cols:
        cleaned[col] = cleaned[col].astype(str)

    # Enforce strict post-clean gate (zero nulls, exact schema) before writing Parquet
    return validate_clean_df(cleaned)


def run_clean(params: ParamsConfig) -> Path:
    """Read raw CSV, clean, run strict post-clean Pandera check, and save Parquet."""
    raw_df = pd.read_csv(params.data.raw_path)
    cleaned_df = clean_dataframe(raw_df, params)

    out_path = params.data.processed_dir / "telco_clean.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(out_path, index=False)

    pos_rate = float(cleaned_df[params.data.target_col].mean())
    print(
        f"[clean] Saved {out_path} ({len(cleaned_df):,} rows x {len(cleaned_df.columns)} cols, "
        f"churn_rate={pos_rate:.2%}, nulls={int(cleaned_df.isna().sum().sum())})"
    )
    return out_path


def main() -> None:
    run_clean(load_params())


if __name__ == "__main__":
    main()
