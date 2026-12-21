"""Unit tests for prediction contract schemas and risk band boundaries."""

from __future__ import annotations

from app.demo_ui import normalize_api_url

from telco_churn.contracts.prediction import assign_risk_band


def test_risk_band_boundaries() -> None:
    # Check exact inclusive/exclusive cutoffs: <0.30 LOW, <0.60 MEDIUM, >=0.60 HIGH
    assert assign_risk_band(0.00) == "LOW"
    assert assign_risk_band(0.299) == "LOW"
    assert assign_risk_band(0.30) == "MEDIUM"
    assert assign_risk_band(0.599) == "MEDIUM"
    assert assign_risk_band(0.60) == "HIGH"
    assert assign_risk_band(0.99) == "HIGH"


def test_normalize_api_url_handles_render_hostport() -> None:
    # Render Blueprint passes internal host:port without http://; helper must normalize it
    assert normalize_api_url("telco-churn-api:10000") == "http://telco-churn-api:10000"
    assert normalize_api_url("https://api.example.com/") == "https://api.example.com"
    assert normalize_api_url("") == "http://localhost:8000"
