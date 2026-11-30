"""Serializable time-series regression configuration and pipeline for R41-T057 (Bike-sharing demand)."""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

REQUIRED_RECORD_SCHEMA = ("record_id", "timestamp", "value")
SUPPORTED_SCHEMA_VERSION = "1.0.0"
ALLOWED_TOP_KEYS = {
    "seed",
    "schema_version",
    "feature_ordering",
    "split_ids",
    "algorithm_settings",
}
ALLOWED_SPLIT_KEYS = {"train", "validation", "test"}
ALLOWED_ALGO_KEYS = {"model_type", "shuffle", "fit_intercept", "regularization_l2"}
SUPPORTED_FEATURES = ("time_index", "lag_1")
SUPPORTED_MODELS = {"ols_trend_lag1"}


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the synthetic 10-day time series fixture."""
    fixture_path = path or (Path(__file__).resolve().parent / "fixture.json")
    with fixture_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("is_synthetic", False):
        raise ValueError("Fixture must be explicitly marked is_synthetic=true.")
    validate_records(payload.get("records", []))
    return payload


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate record schema, strict chronological order, and finite values."""
    if not isinstance(records, list) or len(records) < 3:
        raise ValueError("Incompatible input shape: records must be a list with at least 3 rows.")

    seen_ids: set[str] = set()
    prev_ts: str | None = None
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Incompatible input shape at row {idx}: expected dict.")
        missing = [k for k in REQUIRED_RECORD_SCHEMA if k not in row]
        extra = [k for k in row.keys() if k not in REQUIRED_RECORD_SCHEMA]
        if missing or extra:
            raise ValueError(
                f"Incompatible input shape at row {idx}: missing={missing}, extra={extra}"
            )
        rid = row["record_id"]
        ts = row["timestamp"]
        val = row["value"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid record_id at row {idx}.")
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id: {rid}")
        seen_ids.add(rid)
        if not isinstance(ts, str) or not ts:
            raise ValueError(f"Invalid timestamp at row {rid}.")
        if prev_ts is not None and ts <= prev_ts:
            raise ValueError(f"Timestamps must be strictly increasing: {prev_ts} -> {ts}")
        prev_ts = ts
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Non-numeric or non-finite value at row {rid}.")


def validate_config(config: dict[str, Any], records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Validate serializable config, rejecting unknown or contradictory settings."""
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    unknown_top = set(config.keys()) - ALLOWED_TOP_KEYS
    missing_top = ALLOWED_TOP_KEYS - set(config.keys())
    if unknown_top:
        raise ValueError(f"Unknown configuration fields rejected: {sorted(unknown_top)}")
    if missing_top:
        raise ValueError(f"Missing required configuration fields: {sorted(missing_top)}")

    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    if config["schema_version"] != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version '{config['schema_version']}'; expected '{SUPPORTED_SCHEMA_VERSION}'."
        )

    feature_ordering = config["feature_ordering"]
    if (
        not isinstance(feature_ordering, list)
        or len(feature_ordering) == 0
        or len(set(feature_ordering)) != len(feature_ordering)
        or any(f not in SUPPORTED_FEATURES for f in feature_ordering)
    ):
        raise ValueError(
            f"Invalid feature_ordering {feature_ordering}; allowed features: {list(SUPPORTED_FEATURES)}"
        )

    algo = config["algorithm_settings"]
    if not isinstance(algo, dict):
        raise ValueError("algorithm_settings must be an object.")
    unknown_algo = set(algo.keys()) - ALLOWED_ALGO_KEYS
    missing_algo = ALLOWED_ALGO_KEYS - set(algo.keys())
    if unknown_algo or missing_algo:
        raise ValueError(
            f"Invalid algorithm_settings keys: unknown={sorted(unknown_algo)}, missing={sorted(missing_algo)}"
        )
    if algo["model_type"] not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_type: {algo['model_type']}")
    if algo["shuffle"] is not False:
        raise ValueError("Contradictory setting: shuffle=True is forbidden for chronological time series.")
    if not isinstance(algo["fit_intercept"], bool):
        raise ValueError("fit_intercept must be boolean.")
    reg = algo["regularization_l2"]
    if isinstance(reg, bool) or not isinstance(reg, (int, float)) or reg < 0 or not math.isfinite(float(reg)):
        raise ValueError("regularization_l2 must be a finite non-negative number.")

    split_ids = config["split_ids"]
    if not isinstance(split_ids, dict) or set(split_ids.keys()) != ALLOWED_SPLIT_KEYS:
        raise ValueError("split_ids must contain exactly train, validation, and test.")
    for split_name in ("train", "validation", "test"):
        if not isinstance(split_ids[split_name], list) or not split_ids[split_name]:
            raise ValueError(f"split_ids['{split_name}'] must be a non-empty list.")

    combined = split_ids["train"] + split_ids["validation"] + split_ids["test"]
    if len(set(combined)) != len(combined):
        raise ValueError("Contradictory split_ids: overlapping IDs across splits.")

    if records is not None:
        validate_records(records)
        record_ids = [r["record_id"] for r in records]
        if len(combined) != len(record_ids) or set(combined) != set(record_ids):
            raise ValueError(
                f"Incompatible input shape: config split_ids cover {len(combined)} IDs, "
                f"but input has {len(record_ids)} records."
            )
        if combined != record_ids:
            raise ValueError(
                "Contradictory split_ids: chronological order without shuffling must match record order."
            )

    return config


def save_config(config: dict[str, Any], path: Path) -> None:
    """Validate and serialize configuration as deterministic JSON."""
    validate_config(config)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_config(path: Path | None = None, records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Load and validate configuration from JSON."""
    cfg_path = path or (Path(__file__).resolve().parent / "config.json")
    with cfg_path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)
    return validate_config(config, records=records)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix encountered in OLS solver.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _build_feature_row(
    idx: int,
    records: list[dict[str, Any]],
    feature_ordering: list[str],
    fit_intercept: bool,
) -> list[float]:
    feat_map = {
        "time_index": float(idx),
        "lag_1": float(records[idx - 1]["value"]),
    }
    vec = [feat_map[name] for name in feature_ordering]
    if fit_intercept:
        vec.append(1.0)
    return vec


def run_regression_pipeline(
    config_path: Path | None = None,
    fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Fit ridge-stabilized OLS on training split and evaluate validation/test deterministically."""
    fixture = load_fixture(fixture_path)
    records = fixture["records"]
    config = load_config(config_path, records=records)

    id_to_idx = {r["record_id"]: i for i, r in enumerate(records)}
    feature_ordering = config["feature_ordering"]
    algo = config["algorithm_settings"]
    fit_intercept = algo["fit_intercept"]
    reg = float(algo["regularization_l2"])

    train_indices = [id_to_idx[rid] for rid in config["split_ids"]["train"] if id_to_idx[rid] >= 1]
    if not train_indices:
        raise ValueError("Training split requires at least one observation with lag_1 history.")

    x_train = [_build_feature_row(i, records, feature_ordering, fit_intercept) for i in train_indices]
    y_train = [float(records[i]["value"]) for i in train_indices]

    dim = len(x_train[0])
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for x_row, y_val in zip(x_train, y_train):
        for r in range(dim):
            xty[r] += x_row[r] * y_val
            for c in range(dim):
                xtx[r][c] += x_row[r] * x_row[c]
    for d in range(dim):
        xtx[d][d] += reg

    weights = _solve_linear_system(xtx, xty)

    def predict_split(split_name: str) -> dict[str, Any]:
        split_ids = config["split_ids"][split_name]
        eval_ids = [rid for rid in split_ids if id_to_idx[rid] >= 1]
        preds: list[float] = []
        actuals: list[float] = []
        for rid in eval_ids:
            idx = id_to_idx[rid]
            x_vec = _build_feature_row(idx, records, feature_ordering, fit_intercept)
            y_hat = sum(w * xv for w, xv in zip(weights, x_vec))
            if not math.isfinite(y_hat):
                raise ValueError(f"Non-finite prediction for {rid}")
            preds.append(round(y_hat, 10))
            actuals.append(float(records[idx]["value"]))
        mae = sum(abs(p - y) for p, y in zip(preds, actuals)) / len(preds)
        return {
            "record_ids": eval_ids,
            "actual_values": actuals,
            "predicted_values": preds,
            "prediction_shape": [len(preds)],
            "mae": round(mae, 10),
        }

    return {
        "task_id": "R41-T057",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "config": config,
        "weights": [round(w, 10) for w in weights],
        "splits": config["split_ids"],
        "validation": predict_split("validation"),
        "test": predict_split("test"),
        "environment_versions": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
