"""Simulate clean vs. 4-feature drifted traffic + delayed actual churn labels (local Parquet)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from configs.settings import ParamsConfig, load_env, load_params
from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.models.tune import DEFAULT_LOCAL_TRACKING_URI


def _load_scoring_model(params: ParamsConfig) -> tuple[Any, float]:
    """Load pinned MODEL_VERSION (or @champion) + its persisted OOF threshold."""
    env = load_env()
    uri = env.mlflow_tracking_uri or DEFAULT_LOCAL_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    model_name = params.serving.model_name

    # Prefer explicit pinned MODEL_VERSION; fall back to @champion for local demos
    if env.model_version is not None:
        mv = client.get_model_version(model_name, str(env.model_version))
        model_uri = f"models:/{model_name}/{env.model_version}"
    else:
        mv = client.get_model_version_by_alias(model_name, params.serving.champion_alias)
        model_uri = f"models:/{model_name}/{mv.version}"

    threshold = float(mv.tags.get("threshold", params.evaluation.fallback_threshold))
    return mlflow.sklearn.load_model(model_uri), threshold


def simulate_production_batch(
    ref_df: pd.DataFrame,
    mode: Literal["clean", "covariate", "drift"],
    pipeline: Any | None = None,
    threshold: float = 0.50,
    n_samples: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create simulated current traffic and delayed actual labels for Episode 6 demos.

    Modes:
    - clean: In-distribution sample with original labels.
    - covariate: Shifts 4 correlated input features while retaining original labels.
    - drift: Shifts 4 input features + synthetic concept-drift labels to test Tier 3 Recall alerts.
    """
    rng = np.random.default_rng(seed)
    sample = ref_df.sample(n=min(n_samples, len(ref_df)), replace=True, random_state=seed).copy()
    sample = sample.reset_index(drop=True)

    if mode in ("covariate", "drift"):
        # Shift 4 correlated input features -> unambiguously clears drift_share=0.30 on 9 features
        sample["MonthlyCharges"] = np.round(sample["MonthlyCharges"] + 25.0, 2)
        mask_contract = rng.uniform(0.0, 1.0, size=len(sample)) < 0.80
        sample.loc[mask_contract, "Contract"] = "Month-to-month"

        mask_pay = rng.uniform(0.0, 1.0, size=len(sample)) < 0.75
        sample.loc[mask_pay, "PaymentMethod"] = "Electronic check"

        sample["TotalCharges"] = np.round(sample["tenure"] * sample["MonthlyCharges"], 2)

    # Score with the live model pipeline when available, or shift cached probs in unit tests
    if pipeline is not None:
        probs = np.asarray(pipeline.predict_proba(sample[list(ALL_FEATURES)])[:, 1], dtype=float)
    else:
        probs = sample["predicted_probability"].to_numpy(dtype=float)
        if mode in ("covariate", "drift"):
            probs = np.clip(probs + 0.18, 0.0, 1.0)

    current_df = sample[list(ALL_FEATURES)].copy()
    current_df["predicted_probability"] = np.round(probs, 4)
    current_df["predicted_churn"] = (probs >= threshold).astype(int)

    # Delayed actual churn labels arriving ~30 days later
    delayed_df = current_df[["predicted_probability", "predicted_churn"]].copy()
    actual = sample["Churn"].to_numpy(dtype=int).copy()
    if mode == "drift":
        # Concept drift: previously low-probability customers start churning unexpectedly,
        # causing true Recall to drop sharply below holdout baseline (> max_recall_drop).
        missed_candidates = np.flatnonzero((actual == 0) & (probs < threshold))
        n_flip = min(len(missed_candidates), max(1, int(0.35 * len(missed_candidates))))
        flip_idx = rng.choice(missed_candidates, size=n_flip, replace=False)
        actual[flip_idx] = 1
    delayed_df["Churn"] = actual
    return current_df, delayed_df


def run_simulation(
    params: ParamsConfig,
    mode: Literal["clean", "covariate", "drift"],
    monitoring_dir: Path = Path("reports/monitoring"),
    n_samples: int = 500,
) -> tuple[Path, Path]:
    """Read reference.parquet, score simulated batch, and write current + delayed_labels Parquet."""
    ref_df = pd.read_parquet(monitoring_dir / "reference.parquet")
    pipeline, threshold = _load_scoring_model(params)
    current_df, delayed_df = simulate_production_batch(
        ref_df=ref_df,
        mode=mode,
        pipeline=pipeline,
        threshold=threshold,
        n_samples=n_samples,
        seed=params.split.seed,
    )

    current_path = monitoring_dir / "current.parquet"
    delayed_path = monitoring_dir / "delayed_labels.parquet"
    current_df.to_parquet(current_path, index=False)
    delayed_df.to_parquet(delayed_path, index=False)
    print(
        f"[simulate:{mode}] Wrote {current_path} & {delayed_path} "
        f"(rows={len(current_df)}, avg_prob={current_df['predicted_probability'].mean():.4f})"
    )
    return current_path, delayed_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate clean, covariate, or concept-drift data."
    )
    parser.add_argument("--mode", choices=["clean", "covariate", "drift"], required=True)
    parser.add_argument("--n-samples", type=int, default=500)
    args = parser.parse_args()
    run_simulation(load_params(), mode=args.mode, n_samples=args.n_samples)


if __name__ == "__main__":
    main()
