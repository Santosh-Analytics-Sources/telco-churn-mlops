"""Streamlit Demo UI: Tab 1 (9-field Risk Gauge) + Tab 2 (Batch CSV Scoring)."""

from __future__ import annotations

import io
import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from telco_churn.contracts.features import ALLOWED_CATEGORIES, derive_total_charges


def normalize_api_url(raw_url: str) -> str:
    """Ensure API_BASE_URL includes an HTTP(S) scheme (handles Render hostport)."""
    url = raw_url.strip().rstrip("/")
    if not url:
        return "http://localhost:8000"
    # Render blueprints pass internal host:port without a scheme; prepend http:// safely
    if not url.startswith(("http://", "https://")):
        return f"http://{url}"
    return url


API_BASE_URL = normalize_api_url(os.getenv("API_BASE_URL", "http://localhost:8000"))


def _render_risk_gauge(probability: float, risk_band: str, threshold: float) -> go.Figure:
    """Build a Plotly churn risk gauge marking LOW/MEDIUM/HIGH bands and the OOF cutoff."""
    colors = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100.0, 1),
            number={"suffix": "%"},
            title={"text": f"Churn Risk — {risk_band} (cutoff {threshold:.0%})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": colors.get(risk_band, "#3498db")},
                "steps": [
                    {"range": [0, 30], "color": "#eafaf1"},
                    {"range": [30, 60], "color": "#fef9e7"},
                    {"range": [60, 100], "color": "#fdedec"},
                ],
                "threshold": {
                    "line": {"color": "#2c3e50", "width": 3},
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(height=300, margin={"t": 50, "b": 10, "l": 20, "r": 20})
    return fig


def _sidebar_customer_inputs() -> dict[str, Any]:
    """Collect all 9 contract features from the sidebar with explicit TotalCharges mode."""
    st.sidebar.header("Customer Profile (All 9 Features)")
    contract = st.sidebar.selectbox("Contract", ALLOWED_CATEGORIES["Contract"])
    tenure = st.sidebar.slider("Tenure (months)", min_value=0, max_value=72, value=6)
    monthly = st.sidebar.number_input(
        "MonthlyCharges ($)", min_value=0.0, max_value=250.0, value=85.0, step=1.0
    )

    # Offer estimation convenience while clearly allowing actual historical TotalCharges
    derived_total = derive_total_charges(int(tenure), float(monthly))
    use_estimate = st.sidebar.checkbox(
        "Estimate TotalCharges (tenure x MonthlyCharges)",
        value=True,
        help="Approximation only — uncheck to enter actual historical TotalCharges.",
    )
    if use_estimate:
        st.sidebar.metric("Estimated TotalCharges ($)", f"${derived_total:,.2f}")
        st.sidebar.caption("Approximation only; actual historical billing may differ.")
        total = derived_total
    else:
        total = st.sidebar.number_input(
            "Actual Historical TotalCharges ($)",
            min_value=0.0,
            max_value=50000.0,
            value=derived_total,
            step=10.0,
        )

    internet = st.sidebar.selectbox("InternetService", ALLOWED_CATEGORIES["InternetService"])
    security = st.sidebar.selectbox("OnlineSecurity", ALLOWED_CATEGORIES["OnlineSecurity"])
    tech = st.sidebar.selectbox("TechSupport", ALLOWED_CATEGORIES["TechSupport"])
    payment = st.sidebar.selectbox("PaymentMethod", ALLOWED_CATEGORIES["PaymentMethod"])
    paperless = st.sidebar.selectbox("PaperlessBilling", ALLOWED_CATEGORIES["PaperlessBilling"])

    return {
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
        "Contract": contract,
        "InternetService": internet,
        "OnlineSecurity": security,
        "TechSupport": tech,
        "PaymentMethod": payment,
        "PaperlessBilling": paperless,
    }


def main() -> None:
    st.set_page_config(page_title="Telco Churn Risk Monitor", layout="wide")
    st.title("Telco Customer Churn Predictor")
    st.caption(f"Connected API: `{API_BASE_URL}`")

    payload = _sidebar_customer_inputs()
    tab_single, tab_batch = st.tabs(["Single Customer Risk Gauge", "Batch CSV Scoring"])

    # Delegate all scoring to FastAPI so Streamlit never loads ML artifacts directly
    with tab_single:
        if st.button("Score Customer", type="primary"):
            try:
                resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=15.0)
                if resp.status_code != 200:
                    st.error(f"API error ({resp.status_code}): {resp.text}")
                else:
                    data = resp.json()
                    c1, c2 = st.columns([1.2, 1.0])
                    with c1:
                        fig = _render_risk_gauge(
                            data["churn_probability"], data["risk_band"], data["threshold"]
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    with c2:
                        st.metric("Model Version", f"v{data['model_version']}")
                        st.metric("Predicted Churn", "Yes" if data["predicted_churn"] else "No")
                        if data["top_drivers"]:
                            drv_df = pd.DataFrame(data["top_drivers"])
                            bar = px.bar(
                                drv_df,
                                x="impact",
                                y="feature",
                                orientation="h",
                                title="Top Local SHAP Drivers",
                            )
                            bar.update_layout(height=260, yaxis={"autorange": "reversed"})
                            st.plotly_chart(bar, use_container_width=True)
                    with st.expander("Raw API JSON Response"):
                        st.json(data)
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API at {API_BASE_URL}: {exc}")

    with tab_batch:
        uploaded = st.file_uploader("Upload Customer CSV (max 10 MB, 5,000 rows)", type=["csv"])
        if uploaded is not None and st.button("Score Batch CSV", type="primary"):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
                resp = httpx.post(f"{API_BASE_URL}/predict/batch", files=files, timeout=30.0)
                if resp.status_code != 200:
                    st.error(f"Batch error ({resp.status_code}): {resp.text}")
                else:
                    scored_df = pd.read_csv(io.StringIO(resp.text))
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Customers Scored", f"{len(scored_df):,}")
                    k2.metric("Predicted Churn", f"{int(scored_df['predicted_churn'].sum()):,}")
                    high_pct = float((scored_df["risk_band"] == "HIGH").mean())
                    k3.metric("High-Risk Share", f"{high_pct:.1%}")
                    st.dataframe(scored_df.head(50), use_container_width=True)
                    st.download_button(
                        label="Download Scored CSV",
                        data=resp.content,
                        file_name="telco_churn_scored.csv",
                        mime="text/csv",
                    )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API at {API_BASE_URL}: {exc}")


if __name__ == "__main__":
    main()
