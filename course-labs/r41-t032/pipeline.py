"""Bounded offline CPU-only deterministic split manifest & k-means verification (pure stdlib).

Task: R41-T032 (Seeds (UCI) - k-means: Prevent split leakage).

Implements:
1. Strict schema validation for (record_id, x1, x2) plus optional group_id / user_id / timestamp.
2. Deterministic split manifest builder supporting standard, group/user-isolated, and
   chronological time-series splits, writing exact record IDs per split.
3. Independent split manifest validator rejecting overlapping record IDs, group/user leakage,
   and non-chronological time-series splits.
4. Fixed-centroid assignment check on the literal 6-point fixture:
   (0,0), (0,1), (1,0), (5,5), (5,6), (6,5) -> assignments [0, 0, 0, 1, 1, 1] for
   fixed centroids (0,0) and (5,5).
5. Bounded train-only k-means fit + held-out validation/test evaluation with fixed seed.

All synthetic datasets here are strictly for pipeline verification only and are NOT a
substitute for the UCI Seeds dataset or evidence of real-world/clinical performance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "seeds_kmeans_fixture.json"
)
SYNTHETIC_PIPELINE_DISCLAIMER = (
    "Synthetic fixture results are for pipeline verification only, not evidence of "
    "UCI Seeds real-world or clinical performance."
)
SPLIT_NAMES = ("train", "validation", "test")


class SplitManifestError(ValueError):
    """Raised when input records or split manifests violate leakage or schema rules."""


@dataclass(frozen=True)
class SeedRecord:
    """Validated unsupervised 2D record with stable ID and optional isolation keys."""

    record_id: str
    x1: float
    x2: float
    group_id: str | None = None
    user_id: str | None = None
    timestamp: int | float | None = None

    def features(self) -> tuple[float, float]:
        return (self.x1, self.x2)


def _is_finite_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_non_empty_id(value: Any, field_name: str, index: int) -> str:
    if not isinstance(value, str):
        raise SplitManifestError(
            f"record[{index}] field '{field_name}' must be a non-empty string, got {type(value).__name__}"
        )
    if not value or value.strip() != value:
        raise SplitManifestError(
            f"record[{index}] field '{field_name}' must not be empty or have leading/trailing whitespace"
        )
    return value


def validate_records(records: Sequence[Mapping[str, Any]]) -> list[SeedRecord]:
    """Validate unsupervised records and reject missing, malformed, or duplicate IDs."""
    if isinstance(records, Mapping) or not isinstance(records, Sequence):
        raise SplitManifestError("records must be a sequence of mappings")
    if not records:
        raise SplitManifestError("records must not be empty")

    validated: list[SeedRecord] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise SplitManifestError(f"record[{idx}] must be a mapping")
        if "record_id" not in raw:
            raise SplitManifestError(f"record[{idx}] missing required field 'record_id'")
        record_id = _validate_non_empty_id(raw["record_id"], "record_id", idx)
        if record_id in seen_ids:
            raise SplitManifestError(f"duplicate record_id '{record_id}' at index {idx}")
        seen_ids.add(record_id)

        for coord in ("x1", "x2"):
            if coord not in raw:
                raise SplitManifestError(
                    f"record '{record_id}' missing required field '{coord}'"
                )
            if not _is_finite_real_number(raw[coord]):
                raise SplitManifestError(
                    f"record '{record_id}' field '{coord}' must be a finite real scalar, got {raw[coord]!r}"
                )

        group_id = (
            _validate_non_empty_id(raw["group_id"], "group_id", idx)
            if raw.get("group_id") is not None
            else None
        )
        user_id = (
            _validate_non_empty_id(raw["user_id"], "user_id", idx)
            if raw.get("user_id") is not None
            else None
        )
        ts_val = raw.get("timestamp")
        if ts_val is not None and not _is_finite_real_number(ts_val):
            raise SplitManifestError(
                f"record '{record_id}' field 'timestamp' must be a finite numeric timestamp, got {ts_val!r}"
            )

        validated.append(
            SeedRecord(
                record_id=record_id,
                x1=float(raw["x1"]),
                x2=float(raw["x2"]),
                group_id=group_id,
                user_id=user_id,
                timestamp=ts_val if ts_val is None else (int(ts_val) if isinstance(ts_val, int) else float(ts_val)),
            )
        )
    return validated


def load_fixture(path: Path | str = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load and validate the explicit synthetic Seeds k-means fixture."""
    fixture_path = Path(path)
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    if data.get("data_origin") != "synthetic" or data.get("is_synthetic") is not True:
        raise SplitManifestError("Fixture must be explicitly labeled as synthetic")
    validate_records(data["records"])
    return data


def _allocate_counts(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate integer counts across (train, validation, test) keeping each split >= 1 when total >= 3."""
    if total < 3:
        raise SplitManifestError(
            f"Need at least 3 units/records to create non-empty train/validation/test splits, got {total}"
        )
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise SplitManifestError(f"Split ratios must be 3 positive numbers, got {ratios}")
    norm = sum(ratios)
    r_train, r_val, _ = (r / norm for r in ratios)
    n_train = max(1, int(round(total * r_train)))
    n_val = max(1, int(round(total * r_val)))
    while n_train + n_val >= total:
        if n_train >= n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    n_test = total - n_train - n_val
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise SplitManifestError(
            f"Unable to allocate non-empty splits for total={total} and ratios={ratios}"
        )
    return n_train, n_val, n_test


def _digest_splits(splits: Mapping[str, Sequence[str]]) -> str:
    canonical = json.dumps(
        {name: list(splits[name]) for name in SPLIT_NAMES},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_deterministic_split_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.5, 0.25, 0.25),
    mode: str = "auto",
) -> dict[str, Any]:
    """Create a deterministic, leakage-free train/validation/test manifest.

    Modes:
    - "chronological": sorts strictly by timestamp and takes contiguous chronological slices.
    - "group": keeps all records sharing a group_id and/or user_id in the same split.
    - "standard": deterministic shuffle by (sha256(seed, record_id)) across records.
    - "auto": chooses "group" if group_id/user_id present, else "chronological" if timestamp present,
      else "standard".
    """
    validated = validate_records(records)
    has_group = any(r.group_id is not None or r.user_id is not None for r in validated)
    has_time = all(r.timestamp is not None for r in validated)

    resolved_mode = mode
    if mode == "auto":
        if has_group:
            resolved_mode = "group"
        elif has_time:
            resolved_mode = "chronological"
        else:
            resolved_mode = "standard"

    if resolved_mode not in ("standard", "group", "chronological"):
        raise SplitManifestError(f"Unsupported split mode: {resolved_mode!r}")

    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}

    if resolved_mode == "chronological":
        if not has_time:
            raise SplitManifestError(
                "chronological split mode requires 'timestamp' on every record"
            )
        ordered = sorted(validated, key=lambda r: (float(r.timestamp), r.record_id))  # type: ignore[arg-type]
        n_train, n_val, _ = _allocate_counts(len(ordered), ratios)
        splits["train"] = [r.record_id for r in ordered[:n_train]]
        splits["validation"] = [r.record_id for r in ordered[n_train : n_train + n_val]]
        splits["test"] = [r.record_id for r in ordered[n_train + n_val :]]
        # Reject boundary timestamp ties across splits so chronological boundary is strict.
        by_id = {r.record_id: r for r in ordered}
        max_train_ts = max(float(by_id[rid].timestamp) for rid in splits["train"])  # type: ignore[arg-type]
        min_val_ts = min(float(by_id[rid].timestamp) for rid in splits["validation"])  # type: ignore[arg-type]
        max_val_ts = max(float(by_id[rid].timestamp) for rid in splits["validation"])  # type: ignore[arg-type]
        min_test_ts = min(float(by_id[rid].timestamp) for rid in splits["test"])  # type: ignore[arg-type]
        if max_train_ts >= min_val_ts or max_val_ts >= min_test_ts:
            raise SplitManifestError(
                "Chronological split boundary shares identical timestamp across splits; timestamps must be strictly ordered across splits"
            )

    elif resolved_mode == "group":
        # Merge connected components if both group_id and user_id are supplied.
        unit_buckets: dict[str, list[SeedRecord]] = {}
        for rec in validated:
            if rec.group_id is None and rec.user_id is None:
                unit_key = f"record:{rec.record_id}"
            elif rec.group_id is not None and rec.user_id is not None:
                unit_key = f"group:{rec.group_id}|user:{rec.user_id}"
            elif rec.group_id is not None:
                unit_key = f"group:{rec.group_id}"
            else:
                unit_key = f"user:{rec.user_id}"
            unit_buckets.setdefault(unit_key, []).append(rec)

        # If a user_id spans multiple group_ids (or vice versa), merge them so neither leaks.
        parent: dict[str, str] = {rec.record_id: rec.record_id for rec in validated}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        first_by_group: dict[str, str] = {}
        first_by_user: dict[str, str] = {}
        for rec in validated:
            if rec.group_id is not None:
                if rec.group_id in first_by_group:
                    union(first_by_group[rec.group_id], rec.record_id)
                else:
                    first_by_group[rec.group_id] = rec.record_id
            if rec.user_id is not None:
                if rec.user_id in first_by_user:
                    union(first_by_user[rec.user_id], rec.record_id)
                else:
                    first_by_user[rec.user_id] = rec.record_id

        components: dict[str, list[SeedRecord]] = {}
        for rec in validated:
            components.setdefault(find(rec.record_id), []).append(rec)

        unit_keys = sorted(components.keys())
        rng = random.Random(seed)
        rng.shuffle(unit_keys)
        n_train, n_val, _ = _allocate_counts(len(unit_keys), ratios)
        unit_assignment = (
            [("train", k) for k in unit_keys[:n_train]]
            + [("validation", k) for k in unit_keys[n_train : n_train + n_val]]
            + [("test", k) for k in unit_keys[n_train + n_val :]]
        )
        for split_name, key in unit_assignment:
            recs = sorted(components[key], key=lambda r: r.record_id)
            splits[split_name].extend(r.record_id for r in recs)
        for split_name in SPLIT_NAMES:
            splits[split_name].sort()

    else:  # standard
        ordered_ids = [r.record_id for r in sorted(validated, key=lambda r: r.record_id)]
        rng = random.Random(seed)
        rng.shuffle(ordered_ids)
        n_train, n_val, _ = _allocate_counts(len(ordered_ids), ratios)
        splits["train"] = sorted(ordered_ids[:n_train])
        splits["validation"] = sorted(ordered_ids[n_train : n_train + n_val])
        splits["test"] = sorted(ordered_ids[n_train + n_val :])

    manifest: dict[str, Any] = {
        "task_id": "R41-T032",
        "data_origin": "synthetic",
        "pipeline_verification_only": True,
        "seed": seed,
        "split_mode": resolved_mode,
        "total_records": len(validated),
        "splits": splits,
        "counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "manifest_sha256": _digest_splits(splits),
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
    }
    validate_split_manifest(validated, manifest, require_chronological=(resolved_mode == "chronological"))
    return manifest


def validate_split_manifest(
    records: Sequence[SeedRecord | Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    require_chronological: bool = False,
) -> dict[str, Any]:
    """Audit a split manifest against records and raise SplitManifestError on any leakage."""
    validated = (
        list(records)
        if records and isinstance(records[0], SeedRecord)
        else validate_records(records)  # type: ignore[arg-type]
    )
    by_id: dict[str, SeedRecord] = {r.record_id: r for r in validated}  # type: ignore[union-attr]

    splits = manifest.get("splits")
    if not isinstance(splits, Mapping):
        raise SplitManifestError("Manifest missing 'splits' mapping")

    seen_global: dict[str, str] = {}
    groups_by_split: dict[str, set[str]] = {name: set() for name in SPLIT_NAMES}
    users_by_split: dict[str, set[str]] = {name: set() for name in SPLIT_NAMES}
    timestamps_by_split: dict[str, list[float]] = {name: [] for name in SPLIT_NAMES}

    for split_name in SPLIT_NAMES:
        split_ids = splits.get(split_name)
        if not isinstance(split_ids, Sequence) or isinstance(split_ids, (str, bytes)):
            raise SplitManifestError(f"Split '{split_name}' must be a sequence of record IDs")
        if not split_ids:
            raise SplitManifestError(f"Split '{split_name}' must not be empty")

        seen_in_split: set[str] = set()
        for rid in split_ids:
            if not isinstance(rid, str) or rid not in by_id:
                raise SplitManifestError(
                    f"Split '{split_name}' references unknown record_id {rid!r}"
                )
            if rid in seen_in_split:
                raise SplitManifestError(
                    f"Duplicate record_id {rid!r} inside split '{split_name}'"
                )
            seen_in_split.add(rid)
            if rid in seen_global:
                raise SplitManifestError(
                    f"Record leakage: record_id {rid!r} overlaps between '{seen_global[rid]}' and '{split_name}'"
                )
            seen_global[rid] = split_name

            rec = by_id[rid]
            if rec.group_id is not None:
                groups_by_split[split_name].add(rec.group_id)
            if rec.user_id is not None:
                users_by_split[split_name].add(rec.user_id)
            if rec.timestamp is not None:
                timestamps_by_split[split_name].append(float(rec.timestamp))

    if len(seen_global) != len(by_id):
        missing = sorted(set(by_id.keys()) - set(seen_global.keys()))
        raise SplitManifestError(f"Manifest omits records: {missing}")

    for i, s1 in enumerate(SPLIT_NAMES):
        for s2 in SPLIT_NAMES[i + 1 :]:
            overlap_g = sorted(groups_by_split[s1] & groups_by_split[s2])
            if overlap_g:
                raise SplitManifestError(
                    f"Group leakage: group_id {overlap_g} overlaps between '{s1}' and '{s2}'"
                )
            overlap_u = sorted(users_by_split[s1] & users_by_split[s2])
            if overlap_u:
                raise SplitManifestError(
                    f"User leakage: user_id {overlap_u} overlaps between '{s1}' and '{s2}'"
                )

    if require_chronological or manifest.get("split_mode") == "chronological":
        for name in SPLIT_NAMES:
            if len(timestamps_by_split[name]) != len(splits[name]):
                raise SplitManifestError(
                    f"Chronological manifest split '{name}' contains records missing 'timestamp'"
                )
        if max(timestamps_by_split["train"]) >= min(timestamps_by_split["validation"]):
            raise SplitManifestError(
                "Chronological leakage: train max timestamp >= validation min timestamp"
            )
        if max(timestamps_by_split["validation"]) >= min(timestamps_by_split["test"]):
            raise SplitManifestError(
                "Chronological leakage: validation max timestamp >= test min timestamp"
            )

    return {
        "valid": True,
        "total_records": len(by_id),
        "disjoint_record_ids": True,
        "group_isolated": True,
        "user_isolated": True,
        "chronological_verified": (
            require_chronological or manifest.get("split_mode") == "chronological"
        ),
        "counts": {name: len(splits[name]) for name in SPLIT_NAMES},
    }


def write_split_manifest(manifest: Mapping[str, Any], output_path: Path | str) -> Path:
    """Persist the deterministic split manifest JSON to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def assign_nearest_centroids(
    records: Sequence[SeedRecord | Mapping[str, Any]],
    centroids: Sequence[Sequence[float]],
) -> list[int]:
    """Assign each 2D point to the nearest fixed centroid (deterministic lowest-index tie-break)."""
    if not centroids:
        raise ValueError("centroids must be non-empty")
    validated = (
        list(records)
        if records and isinstance(records[0], SeedRecord)
        else validate_records(records)  # type: ignore[arg-type]
    )
    assignments: list[int] = []
    for rec in validated:
        best_idx = 0
        best_dist = float("inf")
        for idx, c in enumerate(centroids):
            if len(c) != 2:
                raise ValueError(f"Each centroid must be 2D, got {c!r}")
            d2 = (rec.x1 - float(c[0])) ** 2 + (rec.x2 - float(c[1])) ** 2
            if d2 < best_dist - 1e-15:
                best_dist = d2
                best_idx = idx
        assignments.append(best_idx)
    return assignments


def compute_inertia(
    records: Sequence[SeedRecord | Mapping[str, Any]],
    centroids: Sequence[Sequence[float]],
    assignments: Sequence[int],
) -> float:
    """Compute sum of squared Euclidean distances to assigned centroids."""
    validated = (
        list(records)
        if records and isinstance(records[0], SeedRecord)
        else validate_records(records)  # type: ignore[arg-type]
    )
    if len(validated) != len(assignments):
        raise ValueError("records and assignments must have equal length")
    total = 0.0
    for rec, idx in zip(validated, assignments):
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        total += (rec.x1 - cx) ** 2 + (rec.x2 - cy) ** 2
    return total


class BoundedKMeans:
    """Deterministic CPU-only 2D k-means fitted strictly on training records."""

    def __init__(self, n_clusters: int = 2, max_iter: int = 50, seed: int = 42) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed
        self.centroids_: list[tuple[float, float]] | None = None

    def fit(self, train_records: Sequence[SeedRecord | Mapping[str, Any]]) -> "BoundedKMeans":
        validated = (
            list(train_records)
            if train_records and isinstance(train_records[0], SeedRecord)
            else validate_records(train_records)  # type: ignore[arg-type]
        )
        if len(validated) < self.n_clusters:
            raise ValueError("Need at least n_clusters training records")

        rng = random.Random(self.seed)
        indices = sorted(range(len(validated)), key=lambda i: validated[i].record_id)
        chosen = rng.sample(indices, self.n_clusters)
        centroids = [(validated[i].x1, validated[i].x2) for i in chosen]

        for _ in range(self.max_iter):
            labels = assign_nearest_centroids(validated, centroids)
            new_centroids: list[tuple[float, float]] = []
            for k in range(self.n_clusters):
                members = [rec for rec, lbl in zip(validated, labels) if lbl == k]
                if not members:
                    new_centroids.append(centroids[k])
                else:
                    mx = sum(r.x1 for r in members) / len(members)
                    my = sum(r.x2 for r in members) / len(members)
                    new_centroids.append((mx, my))
            shift = sum(
                math.hypot(a[0] - b[0], a[1] - b[1])
                for a, b in zip(centroids, new_centroids)
            )
            centroids = new_centroids
            if shift <= 1e-12:
                break

        self.centroids_ = centroids
        return self

    def predict(self, records: Sequence[SeedRecord | Mapping[str, Any]]) -> list[int]:
        if self.centroids_ is None:
            raise RuntimeError("BoundedKMeans must be fitted before predict")
        return assign_nearest_centroids(records, self.centroids_)


def generate_synthetic_grouped_records(seed: int = 42) -> list[dict[str, Any]]:
    """Generate a small deterministic synthetic grouped 2-cluster dataset for split testing."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    # 8 groups, 2 records each (16 records total), cleanly split across two 2D clusters
    for g_idx in range(8):
        group_id = f"grp-{g_idx + 1:02d}"
        user_id = f"usr-{g_idx + 1:02d}"
        center = (0.0, 0.0) if g_idx % 2 == 0 else (5.0, 5.0)
        for m in range(2):
            rec_num = g_idx * 2 + m + 1
            records.append(
                {
                    "record_id": f"syn-seed-{rec_num:02d}",
                    "x1": round(center[0] + rng.uniform(-0.4, 0.4), 6),
                    "x2": round(center[1] + rng.uniform(-0.4, 0.4), 6),
                    "group_id": group_id,
                    "user_id": user_id,
                    "timestamp": rec_num,
                }
            )
    return records


def run_bounded_pipeline(seed: int = 42, mode: str = "group") -> dict[str, Any]:
    """Run the end-to-end bounded verification pipeline with explicit train-only centroid fitting."""
    records = generate_synthetic_grouped_records(seed=seed)
    manifest = build_deterministic_split_manifest(records, seed=seed, mode=mode)
    by_id = {r["record_id"]: r for r in records}

    train_recs = [by_id[rid] for rid in manifest["splits"]["train"]]
    val_recs = [by_id[rid] for rid in manifest["splits"]["validation"]]
    test_recs = [by_id[rid] for rid in manifest["splits"]["test"]]

    km = BoundedKMeans(n_clusters=2, seed=seed).fit(train_recs)
    assert km.centroids_ is not None
    train_labels = km.predict(train_recs)
    val_labels = km.predict(val_recs)
    test_labels = km.predict(test_recs)

    return {
        "task_id": "R41-T032",
        "data_origin": "synthetic",
        "pipeline_verification_only": True,
        "fit_scope": "train_only",
        "manifest": manifest,
        "centroids": [list(c) for c in km.centroids_],
        "split_inertia": {
            "train": compute_inertia(train_recs, km.centroids_, train_labels),
            "validation": compute_inertia(val_recs, km.centroids_, val_labels),
            "test": compute_inertia(test_recs, km.centroids_, test_labels),
        },
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
    }
