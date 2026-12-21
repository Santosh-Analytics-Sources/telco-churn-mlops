"""Reproducible HTML + JSON EDA report strictly on the training split (zero test leakage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px

from configs.settings import ParamsConfig, load_params


def build_eda_summary(train_df: pd.DataFrame, params: ParamsConfig) -> dict[str, Any]:
    """Compute key distribution and churn-rate statistics from the training split only."""
    target = params.data.target_col
    # Majority accuracy highlights the ~73.5% accuracy trap on imbalanced churn data
    pos_rate = float(train_df[target].mean())
    neg_rate = 1.0 - pos_rate

    churn_by_category: dict[str, dict[str, float]] = {}
    for col in ("Contract", "InternetService", "PaymentMethod"):
        rates = train_df.groupby(col, observed=False)[target].mean().round(4).to_dict()
        churn_by_category[col] = {str(k): float(v) for k, v in rates.items()}

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in params.features.numeric_cols:
        desc = train_df[col].describe()
        numeric_stats[col] = {
            "mean": round(float(desc["mean"]), 2),
            "std": round(float(desc["std"]), 2),
            "min": round(float(desc["min"]), 2),
            "median": round(float(desc["50%"]), 2),
            "max": round(float(desc["max"]), 2),
        }

    return {
        "split": "train_only",
        "rows": len(train_df),
        "columns": len(train_df.columns),
        "null_count": int(train_df.isna().sum().sum()),
        "churn_rate": round(pos_rate, 4),
        "majority_baseline_accuracy": round(max(pos_rate, neg_rate), 4),
        "numeric_summary": numeric_stats,
        "churn_rate_by_category": churn_by_category,
    }


def render_eda_html(train_df: pd.DataFrame, summary: dict[str, Any], target: str) -> str:
    """Build a standalone, interactive Plotly HTML EDA report."""
    plot_df = train_df.copy()
    plot_df["ChurnLabel"] = plot_df[target].map({0: "No", 1: "Yes"})

    fig_balance = px.histogram(
        plot_df,
        x="ChurnLabel",
        color="ChurnLabel",
        title="Target Class Balance (Train Split — Beware the ~73% Accuracy Trap)",
    )
    contract_rates = (
        train_df.groupby("Contract", as_index=False)[target]
        .mean()
        .rename(columns={target: "ChurnRate"})
    )
    fig_contract = px.bar(
        contract_rates,
        x="Contract",
        y="ChurnRate",
        text_auto=".1%",
        title="Churn Rate by Contract Type (Train Split)",
    )
    fig_tenure = px.histogram(
        plot_df,
        x="tenure",
        color="ChurnLabel",
        barmode="overlay",
        nbins=30,
        title="Customer Tenure Distribution by Churn",
    )
    fig_charges = px.box(
        plot_df,
        x="ChurnLabel",
        y="MonthlyCharges",
        color="ChurnLabel",
        title="Monthly Charges vs. Churn",
    )

    # Load Plotly JS once via CDN on the first figure to keep HTML lightweight
    sections = [
        fig_balance.to_html(full_html=False, include_plotlyjs="cdn"),
        fig_contract.to_html(full_html=False, include_plotlyjs=False),
        fig_tenure.to_html(full_html=False, include_plotlyjs=False),
        fig_charges.to_html(full_html=False, include_plotlyjs=False),
    ]
    body = "\n<hr/>\n".join(sections)
    style = (
        "body{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;}"
    )
    maj_acc = summary["majority_baseline_accuracy"]
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Telco Churn EDA Report (Train Split)</title>"
        f"<style>{style}</style>"
        "</head><body>"
        f"<h1>Telco Churn EDA Report (Train Split Only — {summary['rows']:,} rows)</h1>"
        f"<p><strong>Churn Rate:</strong> {summary['churn_rate']:.2%} | "
        f"<strong>Majority Baseline Accuracy:</strong> {maj_acc:.2%} | "
        f"<strong>Nulls:</strong> {summary['null_count']}</p>"
        f"{body}</body></html>"
    )


def run_eda(params: ParamsConfig, report_dir: Path = Path("reports/eda")) -> tuple[Path, Path]:
    """Generate reports/eda/eda_report.html and reports/eda/summary.json from train.parquet."""
    # Read ONLY train.parquet so EDA decisions never peek at the 20% holdout test set
    train_path = params.data.processed_dir / "train.parquet"
    train_df = pd.read_parquet(train_path)

    report_dir.mkdir(parents=True, exist_ok=True)
    summary = build_eda_summary(train_df, params)
    html = render_eda_html(train_df, summary, target=params.data.target_col)

    summary_path = report_dir / "summary.json"
    html_path = report_dir / "eda_report.html"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")

    print(f"[eda] Wrote {html_path} and {summary_path} (train rows={summary['rows']:,})")
    return html_path, summary_path


def main() -> None:
    run_eda(load_params())


if __name__ == "__main__":
    main()
