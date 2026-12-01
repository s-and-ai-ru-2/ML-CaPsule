"""Strict, non-dropping validation for small regression record collections."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from numbers import Real

from fixture import SCHEMA


@dataclass(frozen=True)
class ValidationIssue:
    record_id: str
    field: str
    reason: str


def validate_records(records: Iterable[object]) -> tuple[ValidationIssue, ...]:
    """Return every contract violation; input rows are never filtered or changed."""
    issues = []
    first_row_for_id = {}

    for row_number, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            issues.append(
                ValidationIssue(
                    record_id=f"<row {row_number}>",
                    field="<record>",
                    reason="expected a mapping of schema fields",
                )
            )
            continue

        raw_record_id = record.get("record_id")
        if not isinstance(raw_record_id, str) or not raw_record_id.strip():
            record_id = f"<row {row_number}>"
            issues.append(
                ValidationIssue(
                    record_id=record_id,
                    field="record_id",
                    reason="must be a non-empty string",
                )
            )
        else:
            record_id = raw_record_id
            if record_id in first_row_for_id:
                issues.append(
                    ValidationIssue(
                        record_id=record_id,
                        field="record_id",
                        reason=f"duplicate ID; first seen at row {first_row_for_id[record_id]}",
                    )
                )
            else:
                first_row_for_id[record_id] = row_number

        for field in SCHEMA[1:]:
            if field not in record:
                issues.append(
                    ValidationIssue(
                        record_id=record_id,
                        field=field,
                        reason="required field is missing",
                    )
                )
                continue

            value = record[field]
            if isinstance(value, bool) or not isinstance(value, Real):
                issues.append(
                    ValidationIssue(
                        record_id=record_id,
                        field=field,
                        reason="expected a real numeric scalar",
                    )
                )
            elif not math.isfinite(value):
                issues.append(
                    ValidationIssue(
                        record_id=record_id,
                        field=field,
                        reason="numeric value must be finite",
                    )
                )

    return tuple(issues)
