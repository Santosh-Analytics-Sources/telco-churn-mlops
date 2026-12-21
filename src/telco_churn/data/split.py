"""Strict 80/20 stratified train/test holdout split locked immediately after cleaning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from configs.settings import ParamsConfig, load_params


def split_dataframe(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified holdout split and assert zero index overlap."""
    # Stratify on Churn so train and locked holdout preserve the exact ~26.5% positive rate
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_col],
    )
    # Defensive check guaranteeing zero row overlap between splits
    overlap = set(train_df.index).intersection(test_df.index)
    if overlap:
        raise RuntimeError(f"Data leakage detected: {len(overlap)} overlapping indices.")

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_split(params: ParamsConfig) -> tuple[Path, Path]:
    """Read telco_clean.parquet and persist locked train.parquet and test.parquet."""
    clean_path = params.data.processed_dir / "telco_clean.parquet"
    df = pd.read_parquet(clean_path)

    target_col = params.data.target_col
    train_df, test_df = split_dataframe(
        df=df,
        target_col=target_col,
        test_size=params.split.test_size,
        seed=params.split.seed,
    )

    train_path = params.data.processed_dir / "train.parquet"
    test_path = params.data.processed_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(
        f"[split] Train: {len(train_df):,} rows (churn={train_df[target_col].mean():.2%}) | "
        f"Test (LOCKED holdout): {len(test_df):,} rows (churn={test_df[target_col].mean():.2%})"
    )
    return train_path, test_path


def main() -> None:
    run_split(load_params())


if __name__ == "__main__":
    main()
