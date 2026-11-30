"""Schema validator for bounded 2D projection input records (record_id, x1, x2).

Validates every record in a batch and reports (record_index, record_id, field, reason)
for every failure without silently dropping any record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any


REQUIRED_FIELDS: tuple[str, ...] = ("record_id", "x1", "x2")
NUMERIC_FIELDS: tuple[str, ...] = ("x1", "x2")


@dataclass(frozen=True)
class FieldFailure:
    """Single field-level validation failure for an input record."""

    record_index: int
    record_id: Any
    field: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_index": self.record_index,
            "record_id": self.record_id,
            "field": self.field,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ValidatedRecord:
    """Validated projection record normalized to (record_index, record_id, x1, x2)."""

    record_index: int
    record_id: str
    x1: float
    x2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_index": self.record_index,
            "record_id": self.record_id,
            "x1": self.x1,
            "x2": self.x2,
        }


@dataclass(frozen=True)
class RejectedRecord:
    """Record that failed one or more schema checks, preserved with all reasons."""

    record_index: int
    record_id: Any
    raw_record: Any
    failures: tuple[FieldFailure, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_index": self.record_index,
            "record_id": self.record_id,
            "raw_record": repr(self.raw_record),
            "failures": [item.to_dict() for item in self.failures],
        }


@dataclass(frozen=True)
class ValidationReport:
    """Complete validation outcome accounting for every input record."""

    total_records: int
    valid_records: tuple[ValidatedRecord, ...]
    rejected_records: tuple[RejectedRecord, ...]
    failures: tuple[FieldFailure, ...]
    batch_failures: tuple[FieldFailure, ...] = field(default_factory=tuple)

    @property
    def is_valid(self) -> bool:
        return (
            len(self.rejected_records) == 0
            and len(self.failures) == 0
            and len(self.batch_failures) == 0
        )

    @property
    def valid_count(self) -> int:
        return len(self.valid_records)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_records)

    def format_failures(self) -> str:
        all_failures = list(self.batch_failures) + list(self.failures)
        if not all_failures:
            return "All records valid."
        lines = []
        for item in all_failures:
            rid_display = "<missing>" if item.record_id is None else repr(item.record_id)
            lines.append(
                f"record_index={item.record_index} record_id={rid_display} "
                f"field={item.field}: {item.reason}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_records": self.total_records,
            "valid_count": self.valid_count,
            "rejected_count": self.rejected_count,
            "accounted_records": self.valid_count + self.rejected_count,
            "batch_failures": [item.to_dict() for item in self.batch_failures],
            "failures": [item.to_dict() for item in self.failures],
            "rejected_records": [item.to_dict() for item in self.rejected_records],
            "valid_records": [item.to_dict() for item in self.valid_records],
        }


class SchemaValidationError(ValueError):
    """Raised when projection input validation fails; preserves the full report."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        message = (
            f"Projection input schema validation failed "
            f"({report.rejected_count}/{report.total_records} records rejected, "
            f"{len(report.failures) + len(report.batch_failures)} failure(s)):\n"
            f"{report.format_failures()}"
        )
        super().__init__(message)


def _is_tensor_or_container(value: Any) -> bool:
    """Detect sequences, mappings, binary buffers, and duck-typed arrays/tensors."""
    if isinstance(value, (list, tuple, set, frozenset, dict, range, bytes, bytearray, memoryview)):
        return True
    return hasattr(value, "shape") or hasattr(value, "ndim") or hasattr(value, "__array__")


def _describe_tensor_shape(value: Any) -> str:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"shape={shape}"
    if isinstance(value, (list, tuple)):
        return f"length={len(value)}"
    return f"type={type(value).__name__}"


def _validate_record_id(
    record: Mapping[str, Any],
    record_index: int,
    seen_ids: dict[str, int],
) -> tuple[str | None, Any, list[FieldFailure]]:
    """Validate record_id presence, text cleanliness, and uniqueness."""
    if "record_id" not in record:
        return None, None, [
            FieldFailure(
                record_index=record_index,
                record_id=None,
                field="record_id",
                reason="missing required field 'record_id'",
            )
        ]

    raw_id = record["record_id"]
    if raw_id is None:
        return None, None, [
            FieldFailure(
                record_index=record_index,
                record_id=None,
                field="record_id",
                reason="record_id must not be null/None",
            )
        ]

    if isinstance(raw_id, bool):
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason="malformed identifier: record_id must be a non-empty string, got bool",
            )
        ]

    if _is_tensor_or_container(raw_id):
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason=(
                    "malformed tensor/container data: record_id must be a scalar string, "
                    f"got {type(raw_id).__name__} ({_describe_tensor_shape(raw_id)})"
                ),
            )
        ]

    if not isinstance(raw_id, str):
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason=f"malformed identifier: record_id must be a string, got {type(raw_id).__name__}",
            )
        ]

    try:
        raw_id.encode("utf-8")
    except UnicodeEncodeError:
        return None, repr(raw_id), [
            FieldFailure(
                record_index=record_index,
                record_id=repr(raw_id),
                field="record_id",
                reason="malformed text data: record_id contains invalid Unicode surrogates",
            )
        ]

    if raw_id == "" or raw_id.strip() == "":
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason="missing ID: record_id must not be empty or whitespace-only",
            )
        ]

    if raw_id != raw_id.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_id):
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason=(
                    "malformed text data: record_id contains leading/trailing whitespace "
                    "or ASCII control characters"
                ),
            )
        ]

    if raw_id in seen_ids:
        first_idx = seen_ids[raw_id]
        return None, raw_id, [
            FieldFailure(
                record_index=record_index,
                record_id=raw_id,
                field="record_id",
                reason=f"duplicate record_id {raw_id!r} (first seen at record index {first_idx})",
            )
        ]

    seen_ids[raw_id] = record_index
    return raw_id, raw_id, []


def _validate_numeric_field(
    record: Mapping[str, Any],
    record_index: int,
    report_id: Any,
    field_name: str,
) -> tuple[float | None, FieldFailure | None]:
    """Validate x1 or x2 as a finite real scalar (rejecting text, tensors, bools, NaN/Inf)."""
    if field_name not in record:
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"missing required field '{field_name}'",
        )

    value = record[field_name]
    if value is None:
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: '{field_name}' must not be null/None",
        )

    if isinstance(value, bool):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: boolean is not allowed for '{field_name}'",
        )

    if _is_tensor_or_container(value):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=(
                f"malformed tensor data: expected 0-D scalar number for '{field_name}', "
                f"got {type(value).__name__} ({_describe_tensor_shape(value)})"
            ),
        )

    if isinstance(value, complex):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: complex value is not allowed for '{field_name}'",
        )

    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return None, FieldFailure(
                record_index=record_index,
                record_id=report_id,
                field=field_name,
                reason=f"malformed text data: '{field_name}' contains invalid Unicode text",
            )
        if value.strip() == "":
            reason = (
                f"malformed text data: empty/whitespace string in numeric field '{field_name}'"
            )
        else:
            reason = (
                f"malformed text data: expected finite numeric scalar (int/float) "
                f"for '{field_name}', got string {value!r}"
            )
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=reason,
        )

    if not isinstance(value, (int, float)):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=(
                f"malformed numeric data: expected int/float scalar for '{field_name}', "
                f"got {type(value).__name__}"
            ),
        )

    try:
        numeric_val = float(value)
    except OverflowError:
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: '{field_name}' overflows IEEE-754 float",
        )

    if math.isnan(numeric_val):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: '{field_name}' is NaN",
        )

    if math.isinf(numeric_val):
        return None, FieldFailure(
            record_index=record_index,
            record_id=report_id,
            field=field_name,
            reason=f"malformed numeric data: '{field_name}' is non-finite (+/-Infinity)",
        )

    return numeric_val, None


def validate_projection_records(
    records: Iterable[Any],
    *,
    strict_fields: bool = True,
    allow_empty: bool = False,
) -> ValidationReport:
    """Validate projection input records with schema (record_id, x1, x2).

    Every record in `records` is evaluated completely and accounted for in either
    `valid_records` or `rejected_records`. No failing record is silently dropped.
    """
    if isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            "records must be an iterable of record mappings, not a single mapping or string"
        )

    materialized = list(records)
    total_records = len(materialized)

    if total_records == 0 and not allow_empty:
        batch_failure = FieldFailure(
            record_index=-1,
            record_id=None,
            field="<batch>",
            reason="input batch is empty; at least one record is required",
        )
        return ValidationReport(
            total_records=0,
            valid_records=(),
            rejected_records=(),
            failures=(),
            batch_failures=(batch_failure,),
        )

    valid_records: list[ValidatedRecord] = []
    rejected_records: list[RejectedRecord] = []
    all_failures: list[FieldFailure] = []
    seen_ids: dict[str, int] = {}

    for idx, raw_record in enumerate(materialized):
        if not isinstance(raw_record, Mapping):
            failure = FieldFailure(
                record_index=idx,
                record_id=None,
                field="<record>",
                reason=f"malformed record: expected mapping/dict, got {type(raw_record).__name__}",
            )
            all_failures.append(failure)
            rejected_records.append(
                RejectedRecord(
                    record_index=idx,
                    record_id=None,
                    raw_record=raw_record,
                    failures=(failure,),
                )
            )
            continue

        record_failures: list[FieldFailure] = []

        valid_id, report_id, id_failures = _validate_record_id(raw_record, idx, seen_ids)
        record_failures.extend(id_failures)

        x1_val, x1_failure = _validate_numeric_field(raw_record, idx, report_id, "x1")
        if x1_failure is not None:
            record_failures.append(x1_failure)

        x2_val, x2_failure = _validate_numeric_field(raw_record, idx, report_id, "x2")
        if x2_failure is not None:
            record_failures.append(x2_failure)

        if strict_fields:
            for extra_key in sorted(str(k) for k in raw_record.keys() if k not in REQUIRED_FIELDS):
                record_failures.append(
                    FieldFailure(
                        record_index=idx,
                        record_id=report_id,
                        field=extra_key,
                        reason=(
                            f"unexpected field '{extra_key}'; "
                            f"schema requires only {REQUIRED_FIELDS}"
                        ),
                    )
                )

        if record_failures:
            all_failures.extend(record_failures)
            rejected_records.append(
                RejectedRecord(
                    record_index=idx,
                    record_id=report_id,
                    raw_record=raw_record,
                    failures=tuple(record_failures),
                )
            )
        else:
            assert valid_id is not None and x1_val is not None and x2_val is not None
            valid_records.append(
                ValidatedRecord(
                    record_index=idx,
                    record_id=valid_id,
                    x1=x1_val,
                    x2=x2_val,
                )
            )

    return ValidationReport(
        total_records=total_records,
        valid_records=tuple(valid_records),
        rejected_records=tuple(rejected_records),
        failures=tuple(all_failures),
        batch_failures=(),
    )


def require_valid_projection_records(
    records: Iterable[Any],
    *,
    strict_fields: bool = True,
    allow_empty: bool = False,
) -> list[ValidatedRecord]:
    """Validate projection input records and raise SchemaValidationError on any failure."""
    report = validate_projection_records(
        records,
        strict_fields=strict_fields,
        allow_empty=allow_empty,
    )
    if not report.is_valid:
        raise SchemaValidationError(report)
    return list(report.valid_records)
