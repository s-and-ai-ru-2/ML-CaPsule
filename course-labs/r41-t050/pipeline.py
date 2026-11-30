"""Saved-pipeline interface & schema validation smoke module for R41-T050.

Project/section: Indian rainfall - EDA.
This module implements a bounded, offline, CPU-only saved time-series pipeline
interface on a 10-row consecutive daily synthetic fixture:
  - IDs: d1..d10
  - Values: [10, 12, 11, 13, 15, 14, 16, 18, 17, 19]
  - Chronological split (no shuffling):
      train:      d1..d6 (first 6)
      validation: d7..d8 (next 2)
      test:       d9..d10 (final 2)

Configuration and fitted parameters are serialized exclusively as validated JSON
(never pickle). Reloading requires no training data or credentials at inference
time, and predictions before save vs. after reload agree within tolerance.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
PIPELINE_NAME = "r41-t050-indian-rainfall-eda-saved-pipeline"
MAX_SAMPLES = 64
DEFAULT_SEED = 42
PREDICTION_TOLERANCE = 1e-12

REQUIRED_FIXTURE_COLUMNS = ("record_id", "timestamp", "value")
REQUIRED_INFERENCE_FIELDS = ("record_id", "timestamp")
CANONICAL_IDS = tuple(f"d{i}" for i in range(1, 11))
SPLIT_SIZES = {"train": 6, "validation": 2, "test": 2}
SPLIT_NAMES = ("train", "validation", "test")

SYNTHETIC_ORIGIN_LABEL = "deterministic_synthetic_fixture_not_real_indian_rainfall_data"
CLAIM_SCOPE_LABEL = "pipeline_interface_verification_only_not_real_world_or_clinical_performance"

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
FORBIDDEN_ARTIFACT_SUFFIXES = (".pkl", ".pickle", ".sav", ".joblib", ".dill")


class UnsafeSerializationError(ValueError):
    """Raised when an untrusted pickle/binary format is requested or supplied."""


class SchemaVersionError(ValueError):
    """Raised when a saved pipeline artifact has an unsupported schema version."""


class ArtifactSchemaError(ValueError):
    """Raised when a saved pipeline JSON artifact is missing or has invalid fields."""


class InputSchemaError(ValueError):
    """Raised when inference or fixture records violate the expected schema."""


class SplitOrderError(ValueError):
    """Raised when chronological time-series ordering or split boundaries are violated."""


@dataclass(frozen=True)
class TimeSeriesRecord:
    """Single observation from the consecutive daily time-series fixture."""

    record_id: str
    timestamp: str
    value: float
    data_origin: str = SYNTHETIC_ORIGIN_LABEL


@dataclass(frozen=True)
class InferenceQueryRecord:
    """Inference-time input record requiring only record_id and ISO timestamp."""

    record_id: str
    timestamp: str


def _parse_iso_date(raw_ts: Any, record_id: str) -> dt.date:
    """Parse strict YYYY-MM-DD ISO date string."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise InputSchemaError(f"Record '{record_id}' has missing or non-string timestamp: {raw_ts!r}")
    text = raw_ts.strip()
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise InputSchemaError(
            f"Record '{record_id}' has invalid ISO date timestamp {raw_ts!r}; expected YYYY-MM-DD"
        ) from exc


def _parse_finite_float(raw_val: Any, field_name: str, record_id: str) -> float:
    """Parse finite float value or raise InputSchemaError."""
    if raw_val is None or isinstance(raw_val, bool) or (isinstance(raw_val, str) and not raw_val.strip()):
        raise InputSchemaError(f"Record '{record_id}' missing numeric field '{field_name}'")
    try:
        parsed = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise InputSchemaError(
            f"Record '{record_id}' has non-numeric value {raw_val!r} for '{field_name}'"
        ) from exc
    if not math.isfinite(parsed):
        raise InputSchemaError(
            f"Record '{record_id}' has non-finite value {raw_val!r} for '{field_name}'"
        )
    return parsed


def load_fixture(path: Path | str = FIXTURE_PATH) -> list[TimeSeriesRecord]:
    """Load and validate the 10-row consecutive daily synthetic fixture."""
    fixture_path = Path(path)
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")

    with fixture_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise InputSchemaError("Fixture CSV is missing header row")
        missing = [col for col in REQUIRED_FIXTURE_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise InputSchemaError(f"Fixture CSV missing required column(s): {missing}")
        raw_rows = list(reader)

    if not raw_rows or len(raw_rows) > MAX_SAMPLES:
        raise InputSchemaError(f"Fixture row count must be in [1, {MAX_SAMPLES}], got {len(raw_rows)}")

    records: list[TimeSeriesRecord] = []
    seen_ids: set[str] = set()
    prev_date: dt.date | None = None
    for idx, raw in enumerate(raw_rows):
        record_id = str(raw.get("record_id", "")).strip()
        if not record_id:
            raise InputSchemaError(f"Row {idx} has empty record_id")
        if record_id in seen_ids:
            raise InputSchemaError(f"Duplicate record_id detected: {record_id}")
        seen_ids.add(record_id)

        parsed_date = _parse_iso_date(raw.get("timestamp"), record_id)
        if prev_date is not None and parsed_date <= prev_date:
            raise SplitOrderError(
                f"Timestamps must be strictly consecutive/increasing without shuffling: "
                f"{parsed_date.isoformat()} <= {prev_date.isoformat()}"
            )
        prev_date = parsed_date

        value = _parse_finite_float(raw.get("value"), "value", record_id)
        origin = str(raw.get("data_origin") or SYNTHETIC_ORIGIN_LABEL).strip()
        records.append(
            TimeSeriesRecord(
                record_id=record_id,
                timestamp=parsed_date.isoformat(),
                value=value,
                data_origin=origin,
            )
        )
    return records


def split_chronological(records: list[TimeSeriesRecord]) -> dict[str, list[TimeSeriesRecord]]:
    """Split 10 consecutive observations into 6 train / 2 validation / 2 test without shuffling."""
    expected_total = sum(SPLIT_SIZES.values())
    if len(records) != expected_total:
        raise SplitOrderError(
            f"Expected {expected_total} consecutive observations, got {len(records)}"
        )

    dates = [_parse_iso_date(r.timestamp, r.record_id) for r in records]
    for prev_d, curr_d in zip(dates, dates[1:]):
        if curr_d != prev_d + dt.timedelta(days=1):
            raise SplitOrderError(
                f"Expected consecutive daily observations without shuffling or gaps; "
                f"got {prev_d.isoformat()} followed by {curr_d.isoformat()}"
            )

    train_end = SPLIT_SIZES["train"]
    val_end = train_end + SPLIT_SIZES["validation"]
    return {
        "train": records[:train_end],
        "validation": records[train_end:val_end],
        "test": records[val_end:],
    }


def validate_inference_inputs(raw_inputs: Any) -> list[InferenceQueryRecord]:
    """Validate inference payload schema (record_id, timestamp) without needing targets."""
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise InputSchemaError("Inference input must be a non-empty list of record dicts")
    if len(raw_inputs) > MAX_SAMPLES:
        raise InputSchemaError(f"Inference batch size {len(raw_inputs)} exceeds MAX_SAMPLES={MAX_SAMPLES}")

    validated: list[InferenceQueryRecord] = []
    seen_ids: set[str] = set()
    prev_date: dt.date | None = None
    for idx, item in enumerate(raw_inputs):
        if not isinstance(item, dict):
            raise InputSchemaError(f"Inference item {idx} must be a dict, got {type(item).__name__}")
        missing = [field for field in REQUIRED_INFERENCE_FIELDS if field not in item]
        if missing:
            raise InputSchemaError(f"Inference item {idx} missing required field(s): {missing}")

        raw_id = item["record_id"]
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise InputSchemaError(f"Inference item {idx} must have a non-empty string record_id")
        record_id = raw_id.strip()
        if record_id in seen_ids:
            raise InputSchemaError(f"Duplicate record_id in inference batch: {record_id}")
        seen_ids.add(record_id)

        parsed_date = _parse_iso_date(item["timestamp"], record_id)
        if prev_date is not None and parsed_date <= prev_date:
            raise InputSchemaError(
                f"Inference timestamps must be strictly increasing: "
                f"{parsed_date.isoformat()} <= {prev_date.isoformat()}"
            )
        prev_date = parsed_date
        validated.append(InferenceQueryRecord(record_id=record_id, timestamp=parsed_date.isoformat()))
    return validated


def _guard_safe_json_path(path: Path) -> None:
    """Reject untrusted pickle or binary serialization extensions explicitly."""
    suffix = path.suffix.lower()
    if suffix in FORBIDDEN_ARTIFACT_SUFFIXES:
        raise UnsafeSerializationError(
            f"Refusing unsafe serialization format '{suffix}' for '{path.name}'; use JSON (.json)"
        )
    if suffix != ".json":
        raise ArtifactSchemaError(
            f"Unsupported pipeline artifact extension '{suffix}'; expected '.json'"
        )


class SavedTimeSeriesPipeline:
    """Deterministic time-trend OLS pipeline with explicit JSON save/reload contract."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.schema_version = SCHEMA_VERSION
        self.pipeline_name = PIPELINE_NAME
        self.anchor_timestamp: str | None = None
        self.day_index_mean: float = 0.0
        self.day_index_std: float = 1.0
        self.slope_std: float = 0.0
        self.intercept: float = 0.0
        self.train_record_count: int = 0
        self._is_fitted = False

    def fit(self, train_records: list[TimeSeriesRecord]) -> "SavedTimeSeriesPipeline":
        """Fit standardization and OLS trend strictly on chronological training rows."""
        if len(train_records) < 2:
            raise SplitOrderError("At least 2 chronological training records are required")

        dates = [_parse_iso_date(r.timestamp, r.record_id) for r in train_records]
        for prev_d, curr_d in zip(dates, dates[1:]):
            if curr_d <= prev_d:
                raise SplitOrderError(
                    f"Training records must be strictly chronological: "
                    f"{curr_d.isoformat()} <= {prev_d.isoformat()}"
                )

        anchor = dates[0]
        day_indices = [float((d - anchor).days) for d in dates]
        values = [r.value for r in train_records]

        mean_t = sum(day_indices) / len(day_indices)
        var_t = sum((t - mean_t) ** 2 for t in day_indices) / len(day_indices)
        if var_t <= 0.0:
            raise ValueError("Zero variance in training timestamps; cannot fit trend")
        std_t = math.sqrt(var_t)

        z_indices = [(t - mean_t) / std_t for t in day_indices]
        mean_y = sum(values) / len(values)
        denom = sum(z * z for z in z_indices)
        slope_std = sum(z * (y - mean_y) for z, y in zip(z_indices, values)) / denom

        self.anchor_timestamp = anchor.isoformat()
        self.day_index_mean = mean_t
        self.day_index_std = std_t
        self.slope_std = slope_std
        self.intercept = mean_y
        self.train_record_count = len(train_records)
        self._is_fitted = True
        return self

    def to_artifact_dict(self) -> dict[str, Any]:
        """Export configuration and learned parameters as a pure JSON-serializable dict."""
        if not self._is_fitted or self.anchor_timestamp is None:
            raise RuntimeError("Pipeline must be fitted before serialization")
        return {
            "artifact_format": "json",
            "schema_version": self.schema_version,
            "pipeline_name": self.pipeline_name,
            "data_origin": SYNTHETIC_ORIGIN_LABEL,
            "claim_scope": CLAIM_SCOPE_LABEL,
            "requires_training_data_at_inference": False,
            "requires_credentials_at_inference": False,
            "input_schema": {
                "required_fields": list(REQUIRED_INFERENCE_FIELDS),
                "timestamp_format": "YYYY-MM-DD",
                "ordered_chronologically": True,
            },
            "config": {
                "model_type": "standardized_day_index_ols",
                "seed": self.seed,
                "train_record_count": self.train_record_count,
                "prediction_tolerance": PREDICTION_TOLERANCE,
            },
            "parameters": {
                "anchor_timestamp": self.anchor_timestamp,
                "day_index_mean": self.day_index_mean,
                "day_index_std": self.day_index_std,
                "slope_std": self.slope_std,
                "intercept": self.intercept,
            },
        }

    def save(self, path: Path | str) -> Path:
        """Save pipeline configuration and fitted parameters to a JSON artifact."""
        target = Path(path)
        _guard_safe_json_path(target)
        payload = self.to_artifact_dict()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_artifact_dict(cls, payload: Any) -> "SavedTimeSeriesPipeline":
        """Validate schema/version and reconstruct pipeline without training data."""
        if not isinstance(payload, dict):
            raise ArtifactSchemaError("Pipeline artifact root must be a JSON object")

        if payload.get("artifact_format") != "json":
            raise ArtifactSchemaError(
                f"Unsupported artifact_format {payload.get('artifact_format')!r}; expected 'json'"
            )

        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"Schema version mismatch: expected '{SCHEMA_VERSION}', got {version!r}"
            )

        if payload.get("pipeline_name") != PIPELINE_NAME:
            raise ArtifactSchemaError(
                f"Unexpected pipeline_name {payload.get('pipeline_name')!r}; expected '{PIPELINE_NAME}'"
            )

        input_schema = payload.get("input_schema")
        config = payload.get("config")
        params = payload.get("parameters")
        if not isinstance(input_schema, dict) or not isinstance(config, dict) or not isinstance(params, dict):
            raise ArtifactSchemaError("Artifact missing required sections: input_schema, config, parameters")

        if tuple(input_schema.get("required_fields", [])) != REQUIRED_INFERENCE_FIELDS:
            raise ArtifactSchemaError(
                f"Input schema mismatch in artifact: expected {list(REQUIRED_INFERENCE_FIELDS)}, "
                f"got {input_schema.get('required_fields')!r}"
            )

        required_param_keys = ("anchor_timestamp", "day_index_mean", "day_index_std", "slope_std", "intercept")
        missing_params = [key for key in required_param_keys if key not in params]
        if missing_params:
            raise ArtifactSchemaError(f"Artifact parameters missing key(s): {missing_params}")

        anchor_date = _parse_iso_date(params["anchor_timestamp"], "artifact:anchor_timestamp")
        day_mean = _parse_finite_float(params["day_index_mean"], "day_index_mean", "artifact")
        day_std = _parse_finite_float(params["day_index_std"], "day_index_std", "artifact")
        if day_std <= 0.0:
            raise ArtifactSchemaError(f"Invalid day_index_std={day_std}; must be > 0")
        slope_std = _parse_finite_float(params["slope_std"], "slope_std", "artifact")
        intercept = _parse_finite_float(params["intercept"], "intercept", "artifact")
        seed = int(config.get("seed", DEFAULT_SEED))
        train_count = int(config.get("train_record_count", 0))
        if train_count < 2:
            raise ArtifactSchemaError(f"Invalid train_record_count={train_count}; must be >= 2")

        instance = cls(seed=seed)
        instance.anchor_timestamp = anchor_date.isoformat()
        instance.day_index_mean = day_mean
        instance.day_index_std = day_std
        instance.slope_std = slope_std
        instance.intercept = intercept
        instance.train_record_count = train_count
        instance._is_fitted = True
        return instance

    @classmethod
    def load(cls, path: Path | str) -> "SavedTimeSeriesPipeline":
        """Load and validate a JSON pipeline artifact (never loads pickle)."""
        source = Path(path)
        _guard_safe_json_path(source)
        if not source.exists():
            raise FileNotFoundError(f"Pipeline artifact not found: {source}")

        raw_bytes = source.read_bytes()
        # Reject binary pickle headers even if renamed to .json.
        if raw_bytes.startswith(b"\x80"):
            raise UnsafeSerializationError(
                f"Detected binary pickle signature in '{source.name}'; untrusted pickle loading is forbidden"
            )
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactSchemaError(f"Invalid JSON in pipeline artifact '{source.name}': {exc}") from exc

        return cls.from_artifact_dict(payload)

    def predict(self, raw_inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate inference schema and return deterministic predictions without training data."""
        if not self._is_fitted or self.anchor_timestamp is None:
            raise RuntimeError("Pipeline must be fitted or loaded before calling predict")

        queries = validate_inference_inputs(raw_inputs)
        anchor = dt.date.fromisoformat(self.anchor_timestamp)
        outputs: list[dict[str, Any]] = []
        for query in queries:
            obs_date = dt.date.fromisoformat(query.timestamp)
            day_index = float((obs_date - anchor).days)
            z = (day_index - self.day_index_mean) / self.day_index_std
            pred = self.intercept + self.slope_std * z
            outputs.append(
                {
                    "record_id": query.record_id,
                    "timestamp": query.timestamp,
                    "predicted_value": pred,
                }
            )
        return outputs


def _records_to_inference_payload(records: list[TimeSeriesRecord]) -> list[dict[str, Any]]:
    """Strip ground-truth targets so inference uses only record_id and timestamp."""
    return [{"record_id": rec.record_id, "timestamp": rec.timestamp} for rec in records]


def _mae(preds: list[dict[str, Any]], actuals: list[TimeSeriesRecord]) -> float:
    """Compute Mean Absolute Error between prediction dicts and ground-truth records."""
    return sum(abs(p["predicted_value"] - a.value) for p, a in zip(preds, actuals)) / len(actuals)


def run_saved_pipeline_smoke(
    artifact_path: Path | str,
    fixture_path: Path | str = FIXTURE_PATH,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit on train, save JSON artifact, reload standalone, and verify before/after equivalence."""
    records = load_fixture(fixture_path)
    splits = split_chronological(records)

    pipeline = SavedTimeSeriesPipeline(seed=seed).fit(splits["train"])
    val_payload = _records_to_inference_payload(splits["validation"])
    test_payload = _records_to_inference_payload(splits["test"])

    before_val = pipeline.predict(val_payload)
    before_test = pipeline.predict(test_payload)

    saved_file = pipeline.save(artifact_path)
    reloaded = SavedTimeSeriesPipeline.load(saved_file)

    after_val = reloaded.predict(val_payload)
    after_test = reloaded.predict(test_payload)

    all_before = before_val + before_test
    all_after = after_val + after_test
    max_reload_diff = max(
        abs(b["predicted_value"] - a["predicted_value"])
        for b, a in zip(all_before, all_after)
    )

    return {
        "task": "R41-T050",
        "project_section": "Indian rainfall - EDA",
        "data_origin": SYNTHETIC_ORIGIN_LABEL,
        "claim_scope": CLAIM_SCOPE_LABEL,
        "runtime": {
            "python_version": sys.version.split()[0],
            "device": "cpu",
            "offline": True,
            "seed": seed,
            "external_dependencies": "none (Python standard library only)",
        },
        "artifact": {
            "format": "json",
            "schema_version": SCHEMA_VERSION,
            "path": str(saved_file),
            "requires_training_data_at_inference": False,
            "requires_credentials_at_inference": False,
            "pickle_forbidden": True,
        },
        "splits": {
            "train_ids": [r.record_id for r in splits["train"]],
            "validation_ids": [r.record_id for r in splits["validation"]],
            "test_ids": [r.record_id for r in splits["test"]],
        },
        "before_save": {
            "validation": [
                {**p, "predicted_value": round(p["predicted_value"], 6)} for p in before_val
            ],
            "test": [
                {**p, "predicted_value": round(p["predicted_value"], 6)} for p in before_test
            ],
            "validation_mae": round(_mae(before_val, splits["validation"]), 6),
            "test_mae": round(_mae(before_test, splits["test"]), 6),
        },
        "after_reload": {
            "validation": [
                {**p, "predicted_value": round(p["predicted_value"], 6)} for p in after_val
            ],
            "test": [
                {**p, "predicted_value": round(p["predicted_value"], 6)} for p in after_test
            ],
            "validation_mae": round(_mae(after_val, splits["validation"]), 6),
            "test_mae": round(_mae(after_test, splits["test"]), 6),
        },
        "max_before_after_diff": max_reload_diff,
        "tolerance": PREDICTION_TOLERANCE,
        "within_tolerance": max_reload_diff <= PREDICTION_TOLERANCE,
    }


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        demo_artifact = Path(tmpdir) / "saved_pipeline.json"
        print(json.dumps(run_saved_pipeline_smoke(demo_artifact), indent=2))
