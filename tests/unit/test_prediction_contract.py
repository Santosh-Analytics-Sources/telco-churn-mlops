"""Unit tests for prediction contract schemas and risk band boundaries."""

from __future__ import annotations

from telco_churn.contracts.prediction import assign_risk_band


def test_risk_band_boundaries() -> None:
    assert assign_risk_band(0.00) == "LOW"
    assert assign_risk_band(0.299) == "LOW"
    assert assign_risk_band(0.30) == "MEDIUM"
    assert assign_risk_band(0.599) == "MEDIUM"
    assert assign_risk_band(0.60) == "HIGH"
    assert assign_risk_band(0.99) == "HIGH"
