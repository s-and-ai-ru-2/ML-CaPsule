"""Time-series forecasting interface robustness pipeline for R41-T059 (Melbourne daily min temperatures).

Stated robustness property:
- Valid transformation: input records arriving in a permuted list order with stable record IDs and
  timestamps are canonically aligned into strict chronological order (without randomizing time order),
  preserving exact splits and forecasts.
- Unsupported inputs: missing fields, unseen non-numeric tokens, duplicate IDs, non-finite values, or
  shape mismatches are rejected with ValueError.
- Scope limit: does not claim broad adversarial robustness.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

REQUIRED_SCHEMA = ("record_id", "timestamp", "value")
EXPECTED_SPLIT_IDS = {
    "train": ["d1", "d2", "d3", "d4", "d5", "d6"],
    "validation": ["d7", "d8"],
    "test": ["d9", "d10"],
}


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the synthetic 10-day temperature fixture."""
    fixture_path = path or (Path(__file__).resolve().parent / "fixture.json")
    with fixture_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("is_synthetic", False):
        raise ValueError("Fixture must be explicitly marked is_synthetic=true.")
    align_and_validate_records(payload.get("records", []))
    return payload


def align_and_validate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate schema/types/shape and canonically sort records into chronological order."""
    if not isinstance(records, list) or len(records) != 10:
        raise ValueError(
            f"Shape mismatch: expected 10 daily observations, got {len(records) if isinstance(records, list) else type(records).__name__}."
        )

    seen_ids: set[str] = set()
    seen_timestamps: set[str] = set()
    cleaned: list[dict[str, Any]] = []

    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict.")
        missing = [k for k in REQUIRED_SCHEMA if k not in row]
        extra = [k for k in row.keys() if k not in REQUIRED_SCHEMA]
        if missing:
            raise ValueError(f"Missing required field(s) at row {idx}: {missing}")
        if extra:
            raise ValueError(f"Unexpected extra field(s) at row {idx}: {extra}")

        rid = row["record_id"]
        ts = row["timestamp"]
        val = row["value"]

        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid record_id at row {idx}.")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id: {rid}")
        seen_ids.add(rid)

        if not isinstance(ts, str) or not ts:
            raise ValueError(f"Invalid timestamp for {rid}.")
        if ts in seen_timestamps:
            raise ValueError(f"Duplicate timestamp: {ts}")
        seen_timestamps.add(ts)

        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Unsupported value token for {rid}: {val!r}")

        cleaned.append({"record_id": rid, "timestamp": ts, "value": float(val)})

    # Canonical chronological alignment by timestamp and stable ID (never randomizing time order)
    aligned = sorted(cleaned, key=lambda r: (r["timestamp"], r["record_id"]))
    expected_order = EXPECTED_SPLIT_IDS["train"] + EXPECTED_SPLIT_IDS["validation"] + EXPECTED_SPLIT_IDS["test"]
    if [r["record_id"] for r in aligned] != expected_order:
        raise ValueError(
            f"ID alignment mismatch: expected {expected_order}, got {[r['record_id'] for r in aligned]}"
        )
    return aligned


def permute_record_delivery_order(records: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Simulate out-of-order record delivery while keeping (record_id, timestamp, value) intact."""
    rng = random.Random(seed)
    permuted = [dict(r) for r in records]
    rng.shuffle(permuted)
    return permuted


def run_forecast_pipeline(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fit a deterministic drift forecast on d1..d6 and evaluate d7..d8 (val) and d9..d10 (test)."""
    raw_records = records if records is not None else load_fixture()["records"]
    aligned = align_and_validate_records(raw_records)

    train_rows = aligned[:6]
    val_rows = aligned[6:8]
    test_rows = aligned[8:10]

    # Deterministic average daily drift fit strictly on training observations d1..d6
    drift = (train_rows[-1]["value"] - train_rows[0]["value"]) / (len(train_rows) - 1)

    def forecast_from(start_val: float, rows: list[dict[str, Any]]) -> dict[str, Any]:
        preds: list[float] = []
        actuals: list[float] = []
        prev = start_val
        for row in rows:
            y_hat = round(prev + drift, 10)
            if not math.isfinite(y_hat):
                raise ValueError("Non-finite forecast generated.")
            preds.append(y_hat)
            actuals.append(row["value"])
            prev = row["value"]
        mae = round(sum(abs(p - a) for p, a in zip(preds, actuals)) / len(preds), 10)
        return {
            "record_ids": [r["record_id"] for r in rows],
            "actual_values": actuals,
            "predicted_values": preds,
            "prediction_shape": [len(preds)],
            "mae": mae,
        }

    return {
        "task_id": "R41-T059",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "robustness_scope_note": "Verifies stated ID/timestamp alignment and strict input rejection only; not broad adversarial robustness.",
        "aligned_record_ids": [r["record_id"] for r in aligned],
        "splits": {
            "train": [r["record_id"] for r in train_rows],
            "validation": [r["record_id"] for r in val_rows],
            "test": [r["record_id"] for r in test_rows],
        },
        "train_drift_per_day": round(drift, 10),
        "validation": forecast_from(train_rows[-1]["value"], val_rows),
        "test": forecast_from(val_rows[-1]["value"], test_rows),
    }
