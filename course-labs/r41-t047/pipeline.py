"""Reproducible configuration & feature-selection pipeline for R41-T047.

Project/section: Breast cancer Wisconsin - feature selection.
This module implements a serializable, strictly validated configuration contract
for a bounded, offline, CPU-only binary classification smoke fixture using the
Python standard library. Reloading a serialized configuration reconstructs the
exact splits, feature ordering, selected features, and deterministic predictions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_SAMPLES = 32
SUPPORTED_SCHEMA_VERSION = "1.0.0"
DEFAULT_SEED = 42
ALLOWED_FEATURES = ("x1", "x2")
REQUIRED_CSV_COLUMNS = ("record_id", "group_id", "x1", "x2", "label")
SPLIT_NAMES = ("train", "validation", "test")
ALLOWED_SELECTION_METHODS = ("variance_then_abs_corr", "explicit_top_k")
ALLOWED_CLASSIFIER_KINDS = ("nearest_centroid_selected",)

SYNTHETIC_ORIGIN_LABEL = "synthetic_smoke_fixture_not_real_breast_cancer_wisconsin"
CLAIM_SCOPE_LABEL = "pipeline_interface_verification_only_not_real_world_or_clinical_performance"

LAB_DIR = Path(__file__).resolve().parent
FIXTURE_PATH = LAB_DIR / "fixture.csv"
DEFAULT_CONFIG_PATH = LAB_DIR / "config.json"


class ConfigurationError(ValueError):
    """Raised when a configuration contains unknown, missing, or contradictory settings."""


class InputShapeError(ValueError):
    """Raised when input records or feature batches have an incompatible shape."""


@dataclass(frozen=True)
class SampleRecord:
    """Single bounded tabular observation from the synthetic fixture."""

    record_id: str
    group_id: str
    x1: float
    x2: float
    label: int
    data_origin: str = SYNTHETIC_ORIGIN_LABEL

    def feature_map(self) -> dict[str, float]:
        """Return named feature values."""
        return {"x1": self.x1, "x2": self.x2}

    def vector_for(self, feature_ordering: tuple[str, ...]) -> tuple[float, ...]:
        """Extract ordered feature tuple matching feature_ordering."""
        fmap = self.feature_map()
        return tuple(fmap[name] for name in feature_ordering)


@dataclass(frozen=True)
class SplitAssignment:
    """Explicit record and group IDs assigned to one split."""

    group_ids: tuple[str, ...]
    record_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, list[str]]:
        """Serialize split assignment to JSON-compatible dict."""
        return {
            "group_ids": list(self.group_ids),
            "record_ids": list(self.record_ids),
        }


@dataclass(frozen=True)
class AlgorithmSettings:
    """Validated feature selection and classifier hyperparameters."""

    selection_method: str
    top_k: int
    min_variance: float
    classifier_kind: str
    probability_threshold: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize algorithm settings to JSON-compatible dict."""
        return {
            "selection_method": self.selection_method,
            "top_k": self.top_k,
            "min_variance": self.min_variance,
            "classifier_kind": self.classifier_kind,
            "probability_threshold": self.probability_threshold,
        }


@dataclass(frozen=True)
class PipelineConfig:
    """Complete serializable configuration contract for R41-T047."""

    schema_version: str
    seed: int
    feature_ordering: tuple[str, ...]
    split_ids: dict[str, SplitAssignment]
    algorithm_settings: AlgorithmSettings
    data_origin: str
    claim_scope: str
    environment_versions: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a canonical JSON-serializable dictionary."""
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "feature_ordering": list(self.feature_ordering),
            "split_ids": {
                split_name: self.split_ids[split_name].to_dict()
                for split_name in SPLIT_NAMES
            },
            "algorithm_settings": self.algorithm_settings.to_dict(),
            "data_origin": self.data_origin,
            "claim_scope": self.claim_scope,
            "environment_versions": dict(self.environment_versions),
        }

    def digest(self) -> str:
        """Compute deterministic SHA-256 digest of the canonical configuration."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def collect_environment_versions() -> dict[str, str]:
    """Capture current offline CPU Python runtime versions."""
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "external_dependencies": "none (Python standard library only)",
    }


def build_default_config() -> PipelineConfig:
    """Create the default validated configuration for the 8-row synthetic fixture."""
    raw = {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "seed": DEFAULT_SEED,
        "feature_ordering": ["x1", "x2"],
        "split_ids": {
            "train": {
                "group_ids": ["grp-0", "grp-1"],
                "record_ids": ["rec-00", "rec-01", "rec-04", "rec-05"],
            },
            "validation": {
                "group_ids": ["grp-2"],
                "record_ids": ["rec-02", "rec-06"],
            },
            "test": {
                "group_ids": ["grp-3"],
                "record_ids": ["rec-03", "rec-07"],
            },
        },
        "algorithm_settings": {
            "selection_method": "variance_then_abs_corr",
            "top_k": 1,
            "min_variance": 1e-9,
            "classifier_kind": "nearest_centroid_selected",
            "probability_threshold": 0.5,
        },
        "data_origin": SYNTHETIC_ORIGIN_LABEL,
        "claim_scope": CLAIM_SCOPE_LABEL,
        "environment_versions": collect_environment_versions(),
    }
    return validate_config_dict(raw)


def _require_exact_keys(
    mapping: Any,
    required_keys: tuple[str, ...],
    context: str,
) -> dict[str, Any]:
    """Validate that mapping is a dict with exact expected keys (rejects unknown/missing)."""
    if not isinstance(mapping, dict):
        raise ConfigurationError(f"{context} must be a JSON object")
    expected = set(required_keys)
    actual = set(mapping.keys())
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise ConfigurationError(f"Unknown field(s) in {context}: {unknown}")
    if missing:
        raise ConfigurationError(f"Missing required field(s) in {context}: {missing}")
    return mapping


def _is_strict_int(value: Any) -> bool:
    """Check integer type while excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    """Check finite int/float while excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_config_dict(raw: Any) -> PipelineConfig:
    """Validate raw configuration dictionary, rejecting unknown or contradictory fields."""
    top = _require_exact_keys(
        raw,
        (
            "schema_version",
            "seed",
            "feature_ordering",
            "split_ids",
            "algorithm_settings",
            "data_origin",
            "claim_scope",
            "environment_versions",
        ),
        "config",
    )

    schema_version = top["schema_version"]
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ConfigurationError(
            f"Unsupported schema_version '{schema_version}'; expected '{SUPPORTED_SCHEMA_VERSION}'"
        )

    seed = top["seed"]
    if not _is_strict_int(seed) or seed < 0:
        raise ConfigurationError(f"seed must be a non-negative integer, got {seed!r}")

    raw_features = top["feature_ordering"]
    if not isinstance(raw_features, list) or not raw_features:
        raise ConfigurationError("feature_ordering must be a non-empty list of feature names")
    seen_features: set[str] = set()
    for fname in raw_features:
        if not isinstance(fname, str) or fname not in ALLOWED_FEATURES:
            raise ConfigurationError(
                f"Unknown feature '{fname}' in feature_ordering; allowed: {ALLOWED_FEATURES}"
            )
        if fname in seen_features:
            raise ConfigurationError(f"Duplicate feature '{fname}' in feature_ordering")
        seen_features.add(fname)
    feature_ordering = tuple(raw_features)

    raw_splits = _require_exact_keys(top["split_ids"], SPLIT_NAMES, "split_ids")
    split_ids: dict[str, SplitAssignment] = {}
    seen_groups: dict[str, str] = {}
    seen_records: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        part = _require_exact_keys(
            raw_splits[split_name],
            ("group_ids", "record_ids"),
            f"split_ids.{split_name}",
        )
        gids = part["group_ids"]
        rids = part["record_ids"]
        if not isinstance(gids, list) or not gids or not all(isinstance(g, str) and g for g in gids):
            raise ConfigurationError(f"split_ids.{split_name}.group_ids must be a non-empty string list")
        if not isinstance(rids, list) or not rids or not all(isinstance(r, str) and r for r in rids):
            raise ConfigurationError(f"split_ids.{split_name}.record_ids must be a non-empty string list")
        if len(set(gids)) != len(gids):
            raise ConfigurationError(f"Duplicate group_ids inside split_ids.{split_name}")
        if len(set(rids)) != len(rids):
            raise ConfigurationError(f"Duplicate record_ids inside split_ids.{split_name}")

        for gid in gids:
            if gid in seen_groups:
                raise ConfigurationError(
                    f"Contradictory split_ids: group '{gid}' assigned to both "
                    f"'{seen_groups[gid]}' and '{split_name}'"
                )
            seen_groups[gid] = split_name
        for rid in rids:
            if rid in seen_records:
                raise ConfigurationError(
                    f"Contradictory split_ids: record '{rid}' assigned to both "
                    f"'{seen_records[rid]}' and '{split_name}'"
                )
            seen_records[rid] = split_name

        split_ids[split_name] = SplitAssignment(
            group_ids=tuple(gids),
            record_ids=tuple(rids),
        )

    raw_algo = _require_exact_keys(
        top["algorithm_settings"],
        (
            "selection_method",
            "top_k",
            "min_variance",
            "classifier_kind",
            "probability_threshold",
        ),
        "algorithm_settings",
    )
    selection_method = raw_algo["selection_method"]
    if selection_method not in ALLOWED_SELECTION_METHODS:
        raise ConfigurationError(
            f"Unknown selection_method '{selection_method}'; allowed: {ALLOWED_SELECTION_METHODS}"
        )

    top_k = raw_algo["top_k"]
    if not _is_strict_int(top_k) or top_k < 1:
        raise ConfigurationError(f"top_k must be a positive integer, got {top_k!r}")
    if top_k > len(feature_ordering):
        raise ConfigurationError(
            f"Contradictory settings: top_k={top_k} exceeds len(feature_ordering)={len(feature_ordering)}"
        )

    min_variance = raw_algo["min_variance"]
    if not _is_strict_number(min_variance) or float(min_variance) < 0.0:
        raise ConfigurationError(f"min_variance must be a finite float >= 0, got {min_variance!r}")

    classifier_kind = raw_algo["classifier_kind"]
    if classifier_kind not in ALLOWED_CLASSIFIER_KINDS:
        raise ConfigurationError(
            f"Unknown classifier_kind '{classifier_kind}'; allowed: {ALLOWED_CLASSIFIER_KINDS}"
        )

    prob_thresh = raw_algo["probability_threshold"]
    if not _is_strict_number(prob_thresh) or not (0.0 < float(prob_thresh) < 1.0):
        raise ConfigurationError(
            f"probability_threshold must be strictly in (0, 1), got {prob_thresh!r}"
        )

    data_origin = top["data_origin"]
    if not isinstance(data_origin, str) or "synthetic" not in data_origin.lower():
        raise ConfigurationError(
            "data_origin must explicitly label the synthetic fixture provenance"
        )

    claim_scope = top["claim_scope"]
    if not isinstance(claim_scope, str) or "verification" not in claim_scope.lower():
        raise ConfigurationError(
            "claim_scope must explicitly label results as pipeline verification only"
        )

    env = _require_exact_keys(
        top["environment_versions"],
        ("python_version", "python_implementation", "platform", "external_dependencies"),
        "environment_versions",
    )
    for k, v in env.items():
        if not isinstance(v, str) or not v.strip():
            raise ConfigurationError(f"environment_versions.{k} must be a non-empty string")

    return PipelineConfig(
        schema_version=schema_version,
        seed=seed,
        feature_ordering=feature_ordering,
        split_ids=split_ids,
        algorithm_settings=AlgorithmSettings(
            selection_method=selection_method,
            top_k=top_k,
            min_variance=float(min_variance),
            classifier_kind=classifier_kind,
            probability_threshold=float(prob_thresh),
        ),
        data_origin=data_origin,
        claim_scope=claim_scope,
        environment_versions=dict(env),
    )


def serialize_config(config: PipelineConfig, path: Path | str) -> Path:
    """Write validated configuration to a deterministic JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), indent=2, sort_keys=False) + "\n"
    target.write_text(payload, encoding="utf-8")
    return target


def load_config(path: Path | str) -> PipelineConfig:
    """Load and validate a serialized JSON configuration file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Configuration file not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    return validate_config_dict(raw)


def load_fixture(
    path: Path | str = FIXTURE_PATH,
    required_features: tuple[str, ...] = ALLOWED_FEATURES,
) -> list[SampleRecord]:
    """Load and validate the bounded synthetic CSV fixture and required schema."""
    fixture_path = Path(path)
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")

    with fixture_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise InputShapeError("Fixture CSV is missing header row")
        expected_cols = ("record_id", "group_id", *required_features, "label")
        missing = [col for col in expected_cols if col not in reader.fieldnames]
        if missing:
            raise InputShapeError(f"Incompatible input schema; missing column(s): {missing}")

        rows: list[SampleRecord] = []
        seen_ids: set[str] = set()
        for raw in reader:
            record_id = (raw.get("record_id") or "").strip()
            group_id = (raw.get("group_id") or "").strip()
            if not record_id or not group_id:
                raise InputShapeError("record_id and group_id must be non-empty")
            if record_id in seen_ids:
                raise InputShapeError(f"Duplicate record_id detected: {record_id}")
            seen_ids.add(record_id)

            x1 = float(raw["x1"]) if "x1" in raw else 0.0
            x2 = float(raw["x2"]) if "x2" in raw else 0.0
            if not (math.isfinite(x1) and math.isfinite(x2)):
                raise InputShapeError(f"Non-finite feature value in record {record_id}")

            label_raw = int(raw["label"])
            if label_raw not in (0, 1):
                raise InputShapeError(f"Label must be 0 or 1, got {label_raw}")

            origin = (raw.get("data_origin") or SYNTHETIC_ORIGIN_LABEL).strip()
            rows.append(
                SampleRecord(
                    record_id=record_id,
                    group_id=group_id,
                    x1=x1,
                    x2=x2,
                    label=label_raw,
                    data_origin=origin,
                )
            )

    if not rows:
        raise InputShapeError("Dataset must contain at least one sample")
    if len(rows) > MAX_SAMPLES:
        raise InputShapeError(
            f"Sample budget exceeded: got {len(rows)}, max allowed is {MAX_SAMPLES}"
        )
    return rows


def reconstruct_splits(
    records: list[SampleRecord],
    config: PipelineConfig,
) -> dict[str, list[SampleRecord]]:
    """Reconstruct and verify train/validation/test splits strictly from config.split_ids."""
    by_id = {rec.record_id: rec for rec in records}
    configured_ids = {
        rid
        for split_name in SPLIT_NAMES
        for rid in config.split_ids[split_name].record_ids
    }
    if configured_ids != set(by_id.keys()):
        raise ConfigurationError(
            "Contradictory split_ids: configured record_ids do not match fixture records exactly"
        )

    splits: dict[str, list[SampleRecord]] = {}
    for split_name in SPLIT_NAMES:
        assignment = config.split_ids[split_name]
        allowed_groups = set(assignment.group_ids)
        part: list[SampleRecord] = []
        observed_groups: set[str] = set()
        for rid in assignment.record_ids:
            rec = by_id[rid]
            if rec.group_id not in allowed_groups:
                raise ConfigurationError(
                    f"Contradictory split_ids.{split_name}: record '{rid}' belongs to "
                    f"group '{rec.group_id}', which is not in {sorted(allowed_groups)}"
                )
            observed_groups.add(rec.group_id)
            part.append(rec)

        if observed_groups != allowed_groups:
            raise ConfigurationError(
                f"Contradictory split_ids.{split_name}: declared group_ids {sorted(allowed_groups)} "
                f"do not match observed groups {sorted(observed_groups)}"
            )
        if {rec.label for rec in part} != {0, 1}:
            raise ConfigurationError(
                f"Stratified split '{split_name}' must contain both classes {{0, 1}}"
            )
        splits[split_name] = part
    return splits


def _variance(values: list[float]) -> float:
    """Population variance of a non-empty float list."""
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _abs_pearson_corr(xs: list[float], ys: list[int]) -> float:
    """Absolute Pearson correlation with zero-variance guard."""
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return abs(num / (den_x * den_y))


def _sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


def binary_log_loss(labels: list[int], probabilities: list[float]) -> float:
    """Compute mean binary cross-entropy with clipping."""
    if not labels or len(labels) != len(probabilities):
        raise InputShapeError("labels and probabilities must be non-empty and equal length")
    eps = 1e-12
    total = 0.0
    for y, p in zip(labels, probabilities):
        p_clip = min(max(p, eps), 1.0 - eps)
        total -= y * math.log(p_clip) + (1 - y) * math.log(1.0 - p_clip)
    return total / len(labels)


class ReproducibleFeatureSelectionPipeline:
    """Train-only feature selector + deterministic nearest-centroid classifier."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.selected_features: tuple[str, ...] = ()
        self.feature_scores: dict[str, dict[str, float]] = {}
        self.selected_indices: tuple[int, ...] = ()
        self.neg_centroid: tuple[float, ...] = ()
        self.pos_centroid: tuple[float, ...] = ()
        self._is_fitted = False

    def _validate_feature_batch(self, batch: list[tuple[float, ...]] | list[list[float]]) -> None:
        """Enforce exact expected input shape (N, len(feature_ordering)) and finiteness."""
        if not isinstance(batch, list) or not batch:
            raise InputShapeError("Input feature batch must be a non-empty list of rows")
        expected_dim = len(self.config.feature_ordering)
        for row_idx, row in enumerate(batch):
            if not isinstance(row, (tuple, list)) or len(row) != expected_dim:
                actual_dim = len(row) if isinstance(row, (tuple, list)) else type(row).__name__
                raise InputShapeError(
                    f"Incompatible input shape at row {row_idx}: expected {expected_dim} "
                    f"features {self.config.feature_ordering}, got {actual_dim}"
                )
            for val in row:
                if not _is_strict_number(val):
                    raise InputShapeError(f"Non-numeric or non-finite value in row {row_idx}")

    def fit(self, train_records: list[SampleRecord]) -> "ReproducibleFeatureSelectionPipeline":
        """Fit feature selection and class centroids strictly on training records."""
        if not train_records:
            raise InputShapeError("Training split must not be empty")
        if len(train_records) > MAX_SAMPLES:
            raise InputShapeError(f"Training split exceeds MAX_SAMPLES={MAX_SAMPLES}")

        ordering = self.config.feature_ordering
        labels = [rec.label for rec in train_records]
        if set(labels) != {0, 1}:
            raise ValueError("Training records must include both labels 0 and 1")

        # Deterministic tie-breaking jitter keyed by config.seed
        rng = random.Random(self.config.seed)
        tie_order = {name: idx for idx, name in enumerate(ordering)}
        shuffled = list(ordering)
        rng.shuffle(shuffled)
        seeded_rank = {name: idx for idx, name in enumerate(shuffled)}

        scores: dict[str, dict[str, float]] = {}
        eligible: list[tuple[float, int, str]] = []
        for idx, name in enumerate(ordering):
            col = [rec.feature_map()[name] for rec in train_records]
            var = _variance(col)
            corr = _abs_pearson_corr(col, labels)
            scores[name] = {
                "train_variance": round(var, 6),
                "train_abs_corr": round(corr, 6),
                "input_index": idx,
            }
            if var >= self.config.algorithm_settings.min_variance:
                if self.config.algorithm_settings.selection_method == "explicit_top_k":
                    eligible.append((float(-tie_order[name]), -seeded_rank[name], name))
                else:
                    eligible.append((corr, -seeded_rank[name], name))

        top_k = self.config.algorithm_settings.top_k
        if len(eligible) < top_k:
            raise ConfigurationError(
                f"Contradictory settings: only {len(eligible)} feature(s) passed "
                f"min_variance={self.config.algorithm_settings.min_variance}, "
                f"cannot select top_k={top_k}"
            )

        eligible.sort(reverse=True)
        chosen = [name for _, _, name in eligible[:top_k]]
        # Preserve canonical feature_ordering order among chosen features
        selected = tuple(name for name in ordering if name in chosen)
        selected_indices = tuple(ordering.index(name) for name in selected)

        neg_rows = [rec.vector_for(ordering) for rec in train_records if rec.label == 0]
        pos_rows = [rec.vector_for(ordering) for rec in train_records if rec.label == 1]

        self.feature_scores = scores
        self.selected_features = selected
        self.selected_indices = selected_indices
        self.neg_centroid = tuple(
            sum(row[i] for row in neg_rows) / len(neg_rows) for i in selected_indices
        )
        self.pos_centroid = tuple(
            sum(row[i] for row in pos_rows) / len(pos_rows) for i in selected_indices
        )
        self._is_fitted = True
        return self

    def predict_proba(self, batch: list[tuple[float, ...]] | list[list[float]]) -> list[list[float]]:
        """Predict [P(y=0), P(y=1)] probabilities with shape (N, 2)."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before calling predict_proba")
        self._validate_feature_batch(batch)

        outputs: list[list[float]] = []
        for row in batch:
            sub = [float(row[i]) for i in self.selected_indices]
            dist_neg_sq = sum((v - c) ** 2 for v, c in zip(sub, self.neg_centroid))
            dist_pos_sq = sum((v - c) ** 2 for v, c in zip(sub, self.pos_centroid))
            # Margin = closer to pos_centroid gives positive logit
            logit = 0.5 * (dist_neg_sq - dist_pos_sq)
            p1 = _sigmoid(logit)
            p0 = 1.0 - p1
            outputs.append([p0, p1])
        return outputs

    def predict(self, batch: list[tuple[float, ...]] | list[list[float]]) -> list[int]:
        """Predict binary labels {0, 1} using configured probability_threshold."""
        thresh = self.config.algorithm_settings.probability_threshold
        return [1 if probs[1] >= thresh else 0 for probs in self.predict_proba(batch)]


def _evaluate_split(
    model: ReproducibleFeatureSelectionPipeline,
    records: list[SampleRecord],
) -> dict[str, Any]:
    """Evaluate fitted pipeline on one split with explicit shape and finite metrics."""
    ordering = model.config.feature_ordering
    batch = [rec.vector_for(ordering) for rec in records]
    labels = [rec.label for rec in records]
    proba = model.predict_proba(batch)
    preds = model.predict(batch)
    loss = binary_log_loss(labels, [pair[1] for pair in proba])
    acc = sum(int(p == y) for p, y in zip(preds, labels)) / len(labels)
    return {
        "record_ids": [rec.record_id for rec in records],
        "group_ids": [rec.group_id for rec in records],
        "labels": labels,
        "predictions": preds,
        "probabilities": [[round(p0, 6), round(p1, 6)] for p0, p1 in proba],
        "prediction_shape": [len(preds)],
        "probability_shape": [len(proba), 2],
        "log_loss": round(loss, 6),
        "accuracy": round(acc, 6),
    }


def run_from_config(
    config: PipelineConfig,
    fixture_path: Path | str = FIXTURE_PATH,
) -> dict[str, Any]:
    """Execute the feature-selection smoke pipeline strictly from a validated config."""
    records = load_fixture(fixture_path, required_features=config.feature_ordering)
    splits = reconstruct_splits(records, config)
    pipeline = ReproducibleFeatureSelectionPipeline(config).fit(splits["train"])

    return {
        "task": "R41-T047",
        "project_section": "Breast cancer Wisconsin - feature selection",
        "data_origin": config.data_origin,
        "claim_scope": config.claim_scope,
        "config_digest_sha256": config.digest(),
        "schema_version": config.schema_version,
        "seed": config.seed,
        "feature_ordering": list(config.feature_ordering),
        "selected_features": list(pipeline.selected_features),
        "train_feature_scores": pipeline.feature_scores,
        "recorded_environment_versions": dict(config.environment_versions),
        "runtime_environment_versions": collect_environment_versions(),
        "splits": {
            split_name: _evaluate_split(pipeline, splits[split_name])
            for split_name in SPLIT_NAMES
        },
    }


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else build_default_config()
    print(json.dumps(run_from_config(cfg), indent=2))
