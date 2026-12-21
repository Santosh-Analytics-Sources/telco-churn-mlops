"""Production-safe structured JSON stdout logging (no raw PII or feature payloads)."""

from __future__ import annotations

import sys
from typing import Any

import structlog

_CONFIGURED = False


def configure_logging() -> None:
    """Configure structlog to emit clean JSON lines to stdout."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    # Emit structured JSON to stdout so container/Render log collectors ingest it cleanly
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp_utc"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str = "telco_churn.api") -> Any:
    """Return a configured structlog logger."""
    configure_logging()
    return structlog.get_logger(name)


def log_prediction_event(
    *,
    request_id: str,
    model_version: str,
    latency_ms: float,
    churn_probability: float | None = None,
    risk_band: str | None = None,
    batch_size: int | None = None,
) -> None:
    """Log safe operational metadata only (never logs raw customer features)."""
    # Log only operational metrics & score summaries; omit raw customer features by policy
    logger = get_logger()
    payload: dict[str, Any] = {
        "request_id": request_id,
        "model_version": model_version,
        "latency_ms": round(latency_ms, 2),
    }
    if churn_probability is not None:
        payload["churn_probability"] = round(churn_probability, 4)
    if risk_band is not None:
        payload["risk_band"] = risk_band
    if batch_size is not None:
        payload["batch_size"] = batch_size
    logger.info("prediction_served", **payload)
