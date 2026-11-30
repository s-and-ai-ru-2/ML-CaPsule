#!/usr/bin/env python3
"""Offline, CPU-only, bounded check runner for course-labs/r41-t031.

Exits non-zero whenever any schema check, collinear PCA assertion, pipeline
verification assertion, or unittest discovery fails. Optionally writes
structured inputs, expected-vs-actual comparisons, and tool versions to an
evidence directory (e.g., work/R41-T031/).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pca_svm_pipeline import (
    assert_collinear_projection_matches,
    generate_synthetic_pca_svm_splits,
    load_collinear_fixture,
    run_synthetic_pca_svm_pipeline,
    verify_collinear_projection,
)
from schema_validator import SchemaValidationError, validate_projection_records


def build_negative_schema_cases() -> list[dict[str, Any]]:
    """Construct representative failing batches covering every required failure mode."""
    return [
        {
            "case_name": "missing_and_invalid_record_id",
            "records": [
                {"x1": -2.0, "x2": -2.0},
                {"record_id": "", "x1": -1.0, "x2": -1.0},
                {"record_id": None, "x1": 1.0, "x2": 1.0},
            ],
            "expected_rejected_count": 3,
            "expected_fields": ["record_id", "record_id", "record_id"],
        },
        {
            "case_name": "malformed_numeric_text_and_tensor_data",
            "records": [
                {"record_id": "bad-nan", "x1": float("nan"), "x2": 1.0},
                {"record_id": "bad-inf", "x1": 1.0, "x2": float("inf")},
                {"record_id": "bad-bool", "x1": True, "x2": 2.0},
                {"record_id": "bad-text", "x1": "invalid_float", "x2": 2.0},
                {"record_id": "bad-tensor", "x1": [1.0, 2.0], "x2": [[3.0]]},
            ],
            "expected_rejected_count": 5,
            "expected_fields": ["x1", "x2", "x1", "x1", "x1", "x2"],
        },
        {
            "case_name": "duplicate_record_id_without_silent_drop",
            "records": [
                {"record_id": "dup-01", "x1": -2.0, "x2": -2.0},
                {"record_id": "dup-01", "x1": -1.0, "x2": -1.0},
                {"record_id": "valid-02", "x1": 1.0, "x2": 1.0},
            ],
            "expected_rejected_count": 1,
            "expected_fields": ["record_id"],
        },
    ]


def collect_tool_versions() -> dict[str, Any]:
    """Capture offline runtime and repository metadata without external commands failing."""
    git_branch = "unknown"
    git_head = "unknown"
    try:
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        pass

    optional_packages: dict[str, str] = {}
    for pkg in ("numpy", "scikit-learn", "sklearn", "pandas", "scipy"):
        try:
            mod = __import__(pkg)
            optional_packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            optional_packages[pkg] = "not_installed (pure stdlib used)"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "cpu",
        "execution_mode": "offline_cpu_only_bounded",
        "third_party_dependencies_required": False,
        "optional_packages_detected": optional_packages,
        "git_branch": git_branch,
        "git_head": git_head,
    }


def _json_safe(obj: Any) -> Any:
    """Serialize NaN/Inf cleanly as explicit diagnostic strings in JSON artifacts."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "<float:NaN>"
        if math.isinf(obj):
            return "<float:+Inf>" if obj > 0 else "<float:-Inf>"
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def run_all_checks(
    *,
    simulate_expected_mismatch: bool = False,
    evidence_dir: Path | None = None,
) -> int:
    fixture = load_collinear_fixture()
    valid_report = validate_projection_records(fixture["records"])
    if not valid_report.is_valid:
        raise AssertionError(f"Valid collinear fixture failed validation: {valid_report.format_failures()}")

    collinear_actual = verify_collinear_projection(fixture["records"])
    expected_points = (
        [[-2.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 999.0]]
        if simulate_expected_mismatch
        else fixture["expected"]["reconstructed_points"]
    )
    assert_collinear_projection_matches(
        collinear_actual,
        expected_points=expected_points,
        expected_unit_vector=fixture["expected"]["unit_component_up_to_sign"],
        expected_mean=fixture["expected"]["centered_mean"],
        tol=fixture["expected"]["tolerance"],
    )

    negative_cases = build_negative_schema_cases()
    negative_results: list[dict[str, Any]] = []
    for case in negative_cases:
        rep = validate_projection_records(case["records"])
        if rep.is_valid:
            raise AssertionError(f"Negative schema case '{case['case_name']}' unexpectedly passed")
        if rep.rejected_count != case["expected_rejected_count"]:
            raise AssertionError(
                f"Case '{case['case_name']}': expected rejected_count={case['expected_rejected_count']}, "
                f"got {rep.rejected_count}"
            )
        if rep.valid_count + rep.rejected_count != rep.total_records:
            raise AssertionError("Silent record drop detected in validation accounting")
        actual_fields = [f.field for f in rep.failures]
        if actual_fields != case["expected_fields"]:
            raise AssertionError(
                f"Case '{case['case_name']}': expected fields {case['expected_fields']}, "
                f"got {actual_fields}"
            )
        negative_results.append(
            {
                "case_name": case["case_name"],
                "expected": {
                    "is_valid": False,
                    "rejected_count": case["expected_rejected_count"],
                    "fields": case["expected_fields"],
                },
                "actual": rep.to_dict(),
            }
        )

    splits = generate_synthetic_pca_svm_splits(seed=42)
    pipeline_actual = run_synthetic_pca_svm_pipeline(splits, seed=42)
    if not pipeline_actual["is_synthetic"] or not pipeline_actual["pipeline_verification_only"]:
        raise AssertionError("Pipeline output missing explicit synthetic verification labels")
    if pipeline_actual["test_accuracy"] < 0.9:
        raise AssertionError(
            f"Expected bounded synthetic pipeline verification test_accuracy >= 0.9, "
            f"got {pipeline_actual['test_accuracy']}"
        )

    if simulate_expected_mismatch:
        raise AssertionError("Simulated expected mismatch did not trigger failure")

    # Verify unittest discovery passes with nonzero test count and exit code 0.
    unittest_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(LAB_DIR),
            "-p",
            "test_*.py",
            "-v",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if unittest_proc.returncode != 0:
        raise AssertionError(
            f"unittest discovery failed (exit={unittest_proc.returncode}):\n"
            f"{unittest_proc.stdout}\n{unittest_proc.stderr}"
        )

    # Verify deliberate mismatch run exits non-zero.
    mismatch_proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--simulate-expected-mismatch"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if mismatch_proc.returncode == 0:
        raise AssertionError("Expected --simulate-expected-mismatch check to exit non-zero")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        tool_versions = collect_tool_versions()

        inputs_payload = {
            "collinear_fixture": fixture,
            "negative_schema_cases": _json_safe(negative_cases),
            "synthetic_pca_svm_splits": {
                "metadata": splits.metadata,
                "train_records": splits.train_records,
                "train_labels": splits.train_labels,
                "validation_records": splits.validation_records,
                "validation_labels": splits.validation_labels,
                "test_records": splits.test_records,
                "test_labels": splits.test_labels,
            },
        }
        expected_vs_actual = {
            "task_id": "R41-T031",
            "project_section": "sklearn digits - PCA + SVM (bounded component)",
            "pipeline_verification_only": True,
            "disclaimer": fixture["disclaimer"],
            "valid_fixture_schema_check": {
                "expected": {"is_valid": True, "valid_count": 4, "rejected_count": 0},
                "actual": valid_report.to_dict(),
            },
            "negative_schema_checks": _json_safe(negative_results),
            "collinear_projection_check": {
                "expected": fixture["expected"],
                "actual": collinear_actual,
            },
            "synthetic_pca_svm_pipeline_check": {
                "expected": {
                    "is_synthetic": True,
                    "pipeline_verification_only": True,
                    "split_disjoint_verified": True,
                    "pca_fit_scope": "train_only",
                    "min_test_accuracy": 0.9,
                },
                "actual": pipeline_actual,
            },
            "unittest_discovery_check": {
                "command": "python3 -m unittest discover -s course-labs/r41-t031 -p \"test_*.py\" -v",
                "expected_returncode": 0,
                "actual_returncode": unittest_proc.returncode,
            },
            "deliberate_expected_mismatch_check": {
                "command": "python3 course-labs/r41-t031/run_checks.py --simulate-expected-mismatch",
                "expected_nonzero_exit": True,
                "actual_returncode": mismatch_proc.returncode,
                "captured_output": (mismatch_proc.stdout + mismatch_proc.stderr).strip(),
            },
        }

        (evidence_dir / "inputs.json").write_text(
            json.dumps(inputs_payload, indent=2) + "\n", encoding="utf-8"
        )
        (evidence_dir / "expected_vs_actual.json").write_text(
            json.dumps(expected_vs_actual, indent=2) + "\n", encoding="utf-8"
        )
        (evidence_dir / "tool_versions.json").write_text(
            json.dumps(tool_versions, indent=2) + "\n", encoding="utf-8"
        )
        check_log = (
            "=== Command: python3 -m unittest discover -s course-labs/r41-t031 -p \"test_*.py\" -v ===\n"
            f"Exit code: {unittest_proc.returncode}\n"
            f"{unittest_proc.stdout}"
            f"{unittest_proc.stderr}\n"
            "=== Command: python3 course-labs/r41-t031/run_checks.py --simulate-expected-mismatch ===\n"
            f"Exit code: {mismatch_proc.returncode}\n"
            f"{mismatch_proc.stdout}"
            f"{mismatch_proc.stderr}"
        )
        (evidence_dir / "check_run_output.txt").write_text(check_log, encoding="utf-8")

    print("R41-T031 checks passed:")
    print(f"  - Collinear fixture valid records: {valid_report.valid_count}/{valid_report.total_records}")
    print(
        f"  - Learned 1D PCA component: {collinear_actual['learned_component']} "
        f"(matched sign {collinear_actual['component_alignment']['matched_sign']}, "
        f"max reconstruction error={collinear_actual['max_abs_reconstruction_error']:.3e})"
    )
    print(
        f"  - Flipped-sign max reconstruction error: "
        f"{collinear_actual['max_abs_reconstruction_error_flipped']:.3e}"
    )
    print(
        f"  - Synthetic PCA+SVM (pipeline verification only): "
        f"selected_C={pipeline_actual['selected_C']}, "
        f"train_acc={pipeline_actual['train_accuracy']:.3f}, "
        f"val_acc={pipeline_actual['validation_accuracy']:.3f}, "
        f"test_acc={pipeline_actual['test_accuracy']:.3f}"
    )
    print(f"  - Deliberate mismatch check exit code: {mismatch_proc.returncode} (expected non-zero)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run bounded offline checks for R41-T031.")
    parser.add_argument(
        "--simulate-expected-mismatch",
        action="store_true",
        help="Deliberately alter an expected coordinate to prove the check exits non-zero.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Optional directory to write inputs, expected_vs_actual, tool_versions, and logs.",
    )
    args = parser.parse_args(argv)

    try:
        return run_all_checks(
            simulate_expected_mismatch=args.simulate_expected_mismatch,
            evidence_dir=args.evidence_dir,
        )
    except (AssertionError, SchemaValidationError, ValueError) as exc:
        print(f"CHECK FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
