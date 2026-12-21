"""Raw dataset ingestion (sole DVC owner of data/raw/telco_churn.csv)."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import httpx
import pandas as pd

from configs.settings import load_env, load_params
from telco_churn.contracts.features import ALL_FEATURES

REQUIRED_RAW_COLUMNS = {"customerID", "SeniorCitizen", "Churn", *ALL_FEATURES}


def _sha256(path: Path) -> str:
    # Stream in 64 KB chunks to compute deterministic checksums without loading into RAM
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_raw_csv(path: Path) -> tuple[int, int]:
    # Read TotalCharges as string so blank whitespace rows don't silently fail parsing here
    df = pd.read_csv(path, dtype={"TotalCharges": "string"})
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Raw CSV is empty.")
    return len(df), len(df.columns)


def ingest_raw_data(
    output_path: Path,
    source_url: str,
    local_source: Path | None = None,
    timeout_sec: float = 30.0,
) -> Path:
    """Download or copy IBM Telco Customer Churn CSV and verify its schema."""
    # Write to a temp file first, verify schema, then atomically replace target CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")

    if local_source is not None:
        shutil.copyfile(local_source, tmp_path)
    else:
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            response = client.get(source_url)
            response.raise_for_status()
            tmp_path.write_bytes(response.content)

    rows, cols = _verify_raw_csv(tmp_path)
    tmp_path.replace(output_path)
    digest = _sha256(output_path)[:12]
    print(f"[ingest] Saved {output_path} ({rows:,} rows x {cols} cols, sha256={digest})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw IBM Telco Churn dataset.")
    parser.add_argument("--source", type=Path, default=None, help="Optional local CSV source path.")
    args = parser.parse_args()

    params = load_params()
    env = load_env()
    ingest_raw_data(
        output_path=params.data.raw_path,
        source_url=env.telco_raw_data_url,
        local_source=args.source,
    )


if __name__ == "__main__":
    main()
