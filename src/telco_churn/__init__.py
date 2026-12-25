"""Telco Churn MLOps package."""

import os

__version__ = "0.1.0"

# Hide MLflow's "agent hint" log line so terminal and notebook output stays readable
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
