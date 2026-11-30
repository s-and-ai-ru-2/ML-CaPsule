"""Deterministic leakage-free split manifest and text verification for R41-T042.

This module implements the bounded splitting component for task R41-T042
(IMDB reviews - sentiment with logistic regression):
- Validates text classification records (`record_id`, `text`, `label`) plus optional
  `group_id`, `user_id`, and `timestamp` isolation metadata.
- Generates a deterministic split manifest (`train`, `validation`, `test`) with exact
  record IDs and SHA-256 manifest digest.
- Preserves group/user isolation and chronological time-series ordering when present.
- Rejects overlapping record IDs, overlapping groups/users, or chronological leakage.
- Verifies an offline, CPU-only bag-of-words logistic regression fit strictly on
  training rows.

Note: The included six-record fixture is a fictional text pipeline fixture for
pipeline verification only, not a real IMDb corpus.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

REQUIRED_FIELDS: tuple[str, ...] = ("record_id", "text", "label")
OPTIONAL_ISOLATION_FIELDS: tuple[str, ...] = ("group_id", "user_id", "timestamp")
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixture.json"


class SplitLeakageError(ValueError):
    """Raised when a split manifest violates record, group/user, or time isolation."""


def _parse_timestamp(value: Any) -> float:
    """Parse numeric epoch or ISO-8601 timestamp into a comparable float."""
    if isinstance(value, bool):
        raise ValueError("timestamp must not be bool")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"timestamp must be finite, got {value!r}")
        return float(value)
    if isinstance(value, str) and value.strip():
        normalized = value.strip().replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).timestamp()
    raise ValueError(f"malformed timestamp value: {value!r}")


def validate_text_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate text fixture records and normalize required and optional isolation fields."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be a sequence of mappings")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"row {idx}: record must be a mapping, got {type(rec).__name__}")

        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise ValueError(f"row {idx}: missing required field '{field}'")

        rec_id = rec["record_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"row {idx}: record_id must be a non-empty string")
        if rec_id in seen_ids:
            raise ValueError(f"row {idx}: duplicate record_id '{rec_id}'")
        seen_ids.add(rec_id)

        text = rec["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"row {idx} ({rec_id}): text must be a non-empty string")

        label = rec["label"]
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise ValueError(f"row {idx} ({rec_id}): label must be integer 0 or 1, got {label!r}")

        row_copy: dict[str, Any] = {
            "record_id": rec_id,
            "text": text,
            "label": label,
        }
        for iso_field in ("group_id", "user_id"):
            if iso_field in rec:
                iso_val = rec[iso_field]
                if not isinstance(iso_val, str) or not iso_val.strip():
                    raise ValueError(
                        f"row {idx} ({rec_id}): {iso_field} must be a non-empty string"
                    )
                row_copy[iso_field] = iso_val
        if "timestamp" in rec:
            _parse_timestamp(rec["timestamp"])
            row_copy["timestamp"] = rec["timestamp"]

        validated.append(row_copy)

    if len(validated) < 3:
        raise ValueError("At least 3 records are required to form train/validation/test splits")
    return validated


def _detect_isolation_fields(
    records: Sequence[Mapping[str, Any]],
    group_field: Optional[str],
    time_field: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Determine active group/user and time isolation fields from records."""
    resolved_group = group_field
    if resolved_group is None:
        for candidate in ("group_id", "user_id"):
            if all(candidate in rec for rec in records):
                resolved_group = candidate
                break

    resolved_time = time_field
    if resolved_time is None and all("timestamp" in rec for rec in records):
        resolved_time = "timestamp"

    return resolved_group, resolved_time


def _compute_split_sizes(total: int) -> tuple[int, int, int]:
    """Compute bounded non-empty (train, validation, test) sizes for total >= 3."""
    if total < 3:
        raise ValueError("Need at least 3 items for non-empty train/validation/test splits")
    if total == 6:
        return (4, 1, 1)
    n_train = max(1, round(total * 0.67))
    remaining = total - n_train
    if remaining < 2:
        n_train = total - 2
        remaining = 2
    n_val = max(1, remaining // 2)
    n_test = total - n_train - n_val
    if n_test < 1:
        n_val -= 1
        n_test = 1
    return (n_train, n_val, n_test)


def _compute_manifest_digest(manifest_core: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of canonical split manifest payload."""
    canonical = json.dumps(manifest_core, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_split_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    group_field: Optional[str] = None,
    time_field: Optional[str] = None,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Build a deterministic, leakage-free train/validation/test split manifest."""
    validated = validate_text_records(records)
    active_group, active_time = _detect_isolation_fields(validated, group_field, time_field)
    rng = random.Random(seed)

    if active_time is not None:
        isolation_mode = "chronological_group_isolated" if active_group else "chronological"
        ordered = sorted(
            validated,
            key=lambda r: (_parse_timestamp(r[active_time]), r["record_id"]),
        )
        n_train, n_val, _ = _compute_split_sizes(len(ordered))
        splits = {
            "train": [r["record_id"] for r in ordered[:n_train]],
            "validation": [r["record_id"] for r in ordered[n_train : n_train + n_val]],
            "test": [r["record_id"] for r in ordered[n_train + n_val :]],
        }
    elif active_group is not None:
        isolation_mode = f"group_isolated:{active_group}"
        groups_map: dict[str, list[dict[str, Any]]] = {}
        for rec in sorted(validated, key=lambda r: r["record_id"]):
            groups_map.setdefault(str(rec[active_group]), []).append(rec)

        group_keys = sorted(groups_map.keys())
        if len(group_keys) < 3:
            raise SplitLeakageError(
                f"Group isolation requires at least 3 distinct '{active_group}' values; "
                f"got {len(group_keys)}"
            )
        rng.shuffle(group_keys)
        g_train, g_val, _ = _compute_split_sizes(len(group_keys))
        split_groups = {
            "train": group_keys[:g_train],
            "validation": group_keys[g_train : g_train + g_val],
            "test": group_keys[g_train + g_val :],
        }
        splits = {
            split_name: [
                rec["record_id"]
                for g_key in split_groups[split_name]
                for rec in groups_map[g_key]
            ]
            for split_name in SPLIT_NAMES
        }
    else:
        isolation_mode = "stratified_record_id"
        by_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        for rec in sorted(validated, key=lambda r: r["record_id"]):
            by_label[rec["label"]].append(rec)

        if by_label[0] and by_label[1]:
            rng.shuffle(by_label[0])
            rng.shuffle(by_label[1])
            n_train, n_val, n_test = _compute_split_sizes(len(validated))
            train_ids: list[str] = []
            val_ids: list[str] = []
            test_ids: list[str] = []

            # Interleave classes deterministically after per-class shuffle so training sees both labels.
            neg_iter = [r["record_id"] for r in by_label[0]]
            pos_iter = [r["record_id"] for r in by_label[1]]
            interleaved: list[str] = []
            for idx in range(max(len(neg_iter), len(pos_iter))):
                if idx < len(pos_iter):
                    interleaved.append(pos_iter[idx])
                if idx < len(neg_iter):
                    interleaved.append(neg_iter[idx])

            train_ids = interleaved[:n_train]
            val_ids = interleaved[n_train : n_train + n_val]
            test_ids = interleaved[n_train + n_val : n_train + n_val + n_test]
            splits = {"train": train_ids, "validation": val_ids, "test": test_ids}
        else:
            ordered = sorted(validated, key=lambda r: r["record_id"])
            rng.shuffle(ordered)
            n_train, n_val, _ = _compute_split_sizes(len(ordered))
            splits = {
                "train": [r["record_id"] for r in ordered[:n_train]],
                "validation": [r["record_id"] for r in ordered[n_train : n_train + n_val]],
                "test": [r["record_id"] for r in ordered[n_train + n_val :]],
            }

    manifest_core = {
        "task_id": "R41-T042",
        "seed": seed,
        "isolation_mode": isolation_mode,
        "group_field": active_group,
        "time_field": active_time,
        "splits": splits,
    }
    manifest = {
        **manifest_core,
        "is_synthetic": is_synthetic,
        "evaluation_scope": "pipeline_verification_only_not_real_world_performance",
        "manifest_digest": _compute_manifest_digest(manifest_core),
    }

    validate_split_manifest(
        validated,
        manifest,
        group_field=active_group,
        time_field=active_time,
    )
    return manifest


def validate_split_manifest(
    records: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    group_field: Optional[str] = None,
    time_field: Optional[str] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Validate disjointness, coverage, group/user isolation, and chronological ordering."""
    validated = validate_text_records(records)
    by_id = {rec["record_id"]: rec for rec in validated}

    if "splits" not in manifest or not isinstance(manifest["splits"], Mapping):
        raise SplitLeakageError("Manifest must contain a 'splits' mapping")
    splits = manifest["splits"]

    active_group, active_time = _detect_isolation_fields(validated, group_field, time_field)
    assigned_records: dict[str, str] = {}
    assigned_groups: dict[str, str] = {}
    partitioned: dict[str, list[dict[str, Any]]] = {}

    for split_name in SPLIT_NAMES:
        if split_name not in splits:
            raise SplitLeakageError(f"Manifest missing required split '{split_name}'")
        ids = list(splits[split_name])
        if not ids:
            raise SplitLeakageError(f"Split '{split_name}' must not be empty")

        seen_in_split: set[str] = set()
        split_rows: list[dict[str, Any]] = []
        for rec_id in ids:
            if rec_id in seen_in_split:
                raise SplitLeakageError(
                    f"Duplicate record_id '{rec_id}' inside split '{split_name}'"
                )
            seen_in_split.add(rec_id)

            if rec_id not in by_id:
                raise SplitLeakageError(
                    f"Split '{split_name}' references unknown record_id '{rec_id}'"
                )
            if rec_id in assigned_records:
                raise SplitLeakageError(
                    f"Overlapping record_id '{rec_id}' in '{assigned_records[rec_id]}' and '{split_name}'"
                )
            assigned_records[rec_id] = split_name

            row = by_id[rec_id]
            if active_group is not None:
                group_val = str(row[active_group])
                if group_val in assigned_groups and assigned_groups[group_val] != split_name:
                    raise SplitLeakageError(
                        f"Group leakage for {active_group}='{group_val}': "
                        f"appears in both '{assigned_groups[group_val]}' and '{split_name}'"
                    )
                assigned_groups[group_val] = split_name

            split_rows.append(row)
        partitioned[split_name] = split_rows

    unassigned = sorted(set(by_id.keys()) - set(assigned_records.keys()))
    if unassigned:
        raise SplitLeakageError(f"Records missing from split manifest: {unassigned}")

    if active_time is not None:
        train_max = max(_parse_timestamp(r[active_time]) for r in partitioned["train"])
        val_times = [_parse_timestamp(r[active_time]) for r in partitioned["validation"]]
        test_min = min(_parse_timestamp(r[active_time]) for r in partitioned["test"])
        if train_max > min(val_times):
            raise SplitLeakageError(
                "Chronological leakage: train split contains timestamp after validation split"
            )
        if max(val_times) > test_min:
            raise SplitLeakageError(
                "Chronological leakage: validation split contains timestamp after test split"
            )

    return partitioned


def write_manifest(manifest: Mapping[str, Any], output_path: Path) -> Path:
    """Persist split manifest JSON deterministically to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def _tokenize(text: str) -> list[str]:
    """Simple lowercase whitespace tokenizer for bounded offline verification."""
    return text.lower().split()


def fit_logistic_regression(
    train_records: Sequence[Mapping[str, Any]],
    *,
    epochs: int = 200,
    learning_rate: float = 0.5,
    l2: float = 0.01,
) -> dict[str, Any]:
    """Fit L2-regularized bag-of-words logistic regression on training records only."""
    vocab = sorted({tok for rec in train_records for tok in _tokenize(rec["text"])})
    if not vocab:
        raise ValueError("Training vocabulary is empty")

    weights: dict[str, float] = {tok: 0.0 for tok in vocab}
    bias = 0.0
    n = float(len(train_records))

    for _ in range(epochs):
        grad_w: dict[str, float] = {tok: 0.0 for tok in vocab}
        grad_b = 0.0
        for rec in train_records:
            tokens = set(_tokenize(rec["text"]))
            logit = bias + sum(weights[tok] for tok in tokens if tok in weights)
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            err = prob - float(rec["label"])
            grad_b += err
            for tok in tokens:
                if tok in grad_w:
                    grad_w[tok] += err

        bias -= learning_rate * (grad_b / n)
        for tok in vocab:
            weights[tok] -= learning_rate * ((grad_w[tok] / n) + l2 * weights[tok])

    return {"vocab": vocab, "weights": weights, "bias": bias}


def evaluate_text_classifier(
    records: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate fitted logistic regression parameters on a held-out split."""
    weights = model["weights"]
    bias = float(model["bias"])
    predictions: list[dict[str, Any]] = []
    correct = 0

    for rec in records:
        tokens = set(_tokenize(rec["text"]))
        logit = bias + sum(float(weights[tok]) for tok in tokens if tok in weights)
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        pred = 1 if prob >= 0.5 else 0
        if pred == int(rec["label"]):
            correct += 1
        predictions.append(
            {
                "record_id": rec["record_id"],
                "label": int(rec["label"]),
                "pred": pred,
                "prob": round(prob, 6),
            }
        )

    return {
        "count": len(records),
        "accuracy": correct / len(records),
        "predictions": predictions,
    }


def load_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load the synthetic text fixture JSON from disk."""
    with Path(fixture_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "records" not in payload:
        raise ValueError("Fixture JSON must contain a top-level 'records' key")
    return payload


def run_pipeline(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    *,
    seed: int = 42,
    manifest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build and verify the deterministic split manifest and logistic regression smoke check."""
    payload = load_fixture(fixture_path)
    manifest = build_split_manifest(
        payload["records"],
        seed=seed,
        is_synthetic=bool(payload.get("is_synthetic", True)),
    )
    if manifest_path is not None:
        write_manifest(manifest, manifest_path)

    partitioned = validate_split_manifest(payload["records"], manifest)
    model = fit_logistic_regression(partitioned["train"])
    metrics = {
        split_name: evaluate_text_classifier(partitioned[split_name], model)
        for split_name in SPLIT_NAMES
    }

    return {
        "task_id": "R41-T042",
        "fixture_name": payload.get("fixture_name"),
        "fixture_label": payload.get("fixture_label"),
        "is_synthetic": bool(payload.get("is_synthetic", False)),
        "evaluation_scope": "pipeline_verification_only_not_real_world_performance",
        "manifest": manifest,
        "metrics": metrics,
    }


def main() -> int:
    """CLI entrypoint that builds the manifest and prints JSON verification output."""
    report = run_pipeline()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
