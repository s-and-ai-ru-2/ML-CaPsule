"""Deterministic split manifest creation and leakage checks."""

from datetime import date, datetime, time
from collections.abc import Mapping, Sequence

SPLIT_NAMES = ("train", "validation", "test")


def build_manifest() -> dict[str, tuple[str, ...]]:
    """Return a fresh manifest with the task's exact, stable record IDs."""
    return {
        "train": ("r1", "r2", "r3", "r4"),
        "validation": ("r5",),
        "test": ("r6",),
    }


def _entity_token(value: object, field: str, record_id: str) -> object:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{field} for {record_id} must be a non-empty string or integer")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{field} for {record_id} must be a non-empty string or integer")
    return value


def _normalize_time(value: object, record_id: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            try:
                parsed_date = date.fromisoformat(value)
            except ValueError as error:
                raise ValueError(f"time for {record_id} must be an ISO date or datetime") from error
            return datetime.combine(parsed_date, time.min)
        return parsed
    raise ValueError(f"time for {record_id} must be an ISO date or datetime")


def _require_complete_mapping(
    values: Mapping[str, object], record_ids: set[str], field: str
) -> None:
    missing = sorted(record_ids - set(values))
    if missing:
        raise ValueError(f"{field} missing values for record IDs: {', '.join(missing)}")


def validate_manifest(
    record_ids: Sequence[str],
    manifest: Mapping[str, Sequence[str]],
    *,
    groups: Mapping[str, object] | None = None,
    users: Mapping[str, object] | None = None,
    times: Mapping[str, object] | None = None,
) -> None:
    """Raise ValueError when membership, group/user isolation, or chronology leaks."""
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("dataset record IDs must be unique")
    if any(not isinstance(record_id, str) or not record_id.strip() for record_id in record_ids):
        raise ValueError("dataset record IDs must be non-empty strings")
    if set(manifest) != set(SPLIT_NAMES):
        raise ValueError("manifest must contain exactly train, validation, and test")

    known_ids = set(record_ids)
    assignment: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        split_ids = manifest[split_name]
        if not split_ids:
            raise ValueError(f"{split_name} split must not be empty")
        for record_id in split_ids:
            if record_id not in known_ids:
                raise ValueError(f"unknown record ID in {split_name}: {record_id}")
            if record_id in assignment:
                raise ValueError(
                    f"record ID {record_id} overlaps {assignment[record_id]} and {split_name}"
                )
            assignment[record_id] = split_name

    missing_ids = sorted(known_ids - set(assignment))
    if missing_ids:
        raise ValueError(f"record IDs not assigned to a split: {', '.join(missing_ids)}")

    for field, values in (("group", groups), ("user", users)):
        if values is None:
            continue
        _require_complete_mapping(values, known_ids, field)
        split_for_entity = {}
        for record_id in record_ids:
            entity = _entity_token(values[record_id], field, record_id)
            split_name = assignment[record_id]
            prior_split = split_for_entity.get(entity)
            if prior_split is not None and prior_split != split_name:
                raise ValueError(
                    f"{field} {entity!r} crosses {prior_split} and {split_name} splits"
                )
            split_for_entity[entity] = split_name

    if times is not None:
        _require_complete_mapping(times, known_ids, "time")
        normalized = {
            record_id: _normalize_time(times[record_id], record_id)
            for record_id in record_ids
        }
        awareness = {value.utcoffset() is not None for value in normalized.values()}
        if len(awareness) > 1:
            raise ValueError("time values must consistently be timezone-aware or naive")

        boundaries = []
        for split_name in SPLIT_NAMES:
            split_times = [normalized[record_id] for record_id in manifest[split_name]]
            boundaries.append((min(split_times), max(split_times)))
        for earlier, later in zip(boundaries, boundaries[1:]):
            if earlier[1] >= later[0]:
                raise ValueError(
                    "time splits must be strictly chronological with no shared boundary times"
                )
