"""Unsupervised nearest-centroid clustering and error-analysis report for R41-T058."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_SCHEMA = ("record_id", "x1", "x2")


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the synthetic 6-point RFM clustering fixture."""
    fixture_path = path or (Path(__file__).resolve().parent / "fixture.json")
    with fixture_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("is_synthetic", False):
        raise ValueError("Fixture must be explicitly marked is_synthetic=true.")
    validate_records(payload.get("records", []))
    return payload


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate point schema, unique IDs, and finite coordinates."""
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("records must be a non-empty list.")
    seen_ids: set[str] = set()
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict.")
        missing = [k for k in REQUIRED_SCHEMA if k not in row]
        if missing:
            raise ValueError(f"Row {idx} missing required fields: {missing}")
        rid = row["record_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Row {idx} invalid record_id.")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id: {rid}")
        seen_ids.add(rid)
        for coord in ("x1", "x2"):
            val = row[coord]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Row {rid} coordinate {coord} must be finite numeric.")


def validate_splits(records: list[dict[str, Any]], split_spec: dict[str, list[str]]) -> dict[str, list[dict[str, Any]]]:
    """Ensure explicit disjoint train/validation/test record separation."""
    by_id = {r["record_id"]: r for r in records}
    required = ("train", "validation", "test")
    if set(split_spec.keys()) != set(required):
        raise ValueError(f"explicit_splits must have keys {required}.")
    seen: set[str] = set()
    out: dict[str, list[dict[str, Any]]] = {}
    for split_name in required:
        ids = split_spec[split_name]
        if not ids:
            raise ValueError(f"Split '{split_name}' must not be empty.")
        rows = []
        for rid in ids:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'.")
            if rid in seen:
                raise ValueError(f"Split leakage detected for record_id '{rid}'.")
            seen.add(rid)
            rows.append(by_id[rid])
        out[split_name] = rows
    if len(seen) != len(records):
        raise ValueError("All records must be partitioned across train/validation/test.")
    return out


def assign_nearest_centroids(
    records: list[dict[str, Any]],
    centroids: dict[int, tuple[float, float]] | dict[str, list[float]],
) -> list[int]:
    """Assign each point to its nearest centroid by squared Euclidean distance (deterministic tie-break)."""
    validate_records(records)
    if not centroids:
        raise ValueError("centroids must be non-empty.")

    parsed_centroids: list[tuple[int, float, float]] = []
    for k, coords in centroids.items():
        cid = int(k)
        if len(coords) != 2:
            raise ValueError(f"Centroid {k} must have 2 coordinates.")
        cx, cy = float(coords[0]), float(coords[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"Centroid {k} has non-finite coordinates.")
        parsed_centroids.append((cid, cx, cy))
    parsed_centroids.sort(key=lambda item: item[0])

    assignments: list[int] = []
    for row in records:
        x1, x2 = float(row["x1"]), float(row["x2"])
        best_cid, _, _ = min(
            parsed_centroids,
            key=lambda c: ((x1 - c[1]) ** 2 + (x2 - c[2]) ** 2, c[0]),
        )
        assignments.append(best_cid)
    return assignments


def build_error_analysis_report(
    records: list[dict[str, Any]],
    expected_values: list[int],
    predicted_values: list[int],
    reason_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a structured error-analysis report containing only mismatched predictions."""
    validate_records(records)
    if len(expected_values) != len(records) or len(predicted_values) != len(records):
        raise ValueError("expected_values and predicted_values must match len(records).")

    reasons = reason_overrides or {}
    error_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for row, exp_val, pred_val in zip(records, expected_values, predicted_values):
        if exp_val != pred_val:
            rid = row["record_id"]
            reason = reasons.get(rid, "centroid_assignment_mismatch")
            error_rows.append(
                {
                    "record_id": rid,
                    "expected_value": exp_val,
                    "predicted_value": pred_val,
                    "reason_category": reason,
                }
            )
            reason_counts[reason] += 1

    total = len(records)
    error_count = len(error_rows)
    correct_count = total - error_count
    return {
        "task_id": "R41-T058",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "summary": {
            "total_records": total,
            "correct_count": correct_count,
            "error_count": error_count,
            "counts_by_reason": dict(sorted(reason_counts.items())),
        },
        "error_rows": error_rows,
    }


def run_error_analysis_smoke(
    injected_error_id: str = "p3",
    injected_wrong_cluster: int = 1,
    fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Run nearest-centroid assignment and produce both clean and injected-error reports."""
    fixture = load_fixture(fixture_path)
    records = fixture["records"]
    splits = validate_splits(records, fixture["explicit_splits"])
    centroids = fixture["fixed_centroids"]

    expected = assign_nearest_centroids(records, centroids)
    clean_report = build_error_analysis_report(records, expected, expected)

    id_to_idx = {r["record_id"]: i for i, r in enumerate(records)}
    if injected_error_id not in id_to_idx:
        raise ValueError(f"Unknown injected_error_id: {injected_error_id}")
    injected_preds = list(expected)
    target_idx = id_to_idx[injected_error_id]
    if injected_wrong_cluster == expected[target_idx]:
        raise ValueError("injected_wrong_cluster must differ from expected assignment.")
    injected_preds[target_idx] = injected_wrong_cluster

    injected_report = build_error_analysis_report(
        records,
        expected,
        injected_preds,
        reason_overrides={injected_error_id: "deliberately_injected_wrong_prediction"},
    )

    return {
        "task_id": "R41-T058",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "splits": {name: [r["record_id"] for r in rows] for name, rows in splits.items()},
        "fixed_centroids": centroids,
        "nearest_centroid_assignments": expected,
        "clean_report": clean_report,
        "injected_error_report": injected_report,
    }
