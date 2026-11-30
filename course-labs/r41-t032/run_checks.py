#!/usr/bin/env python3
"""Offline, CPU-only, bounded check runner for course-labs/r41-t032."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    SplitManifestError,
    assign_nearest_centroids,
    build_deterministic_split_manifest,
    generate_synthetic_grouped_records,
    load_fixture,
    run_bounded_pipeline,
    validate_split_manifest,
)


def collect_tool_versions() -> dict[str, Any]:
    git_branch = "unknown"
    git_head = "unknown"
    try:
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        pass

    optional_packages: dict[str, str] = {}
    for pkg in ("numpy", "scikit-learn", "sklearn", "pandas"):
        try:
            mod = __import__(pkg)
            optional_packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            optional_packages[pkg] = "not_installed (pure stdlib used)"

    return {
        "task_id": "R41-T032",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runtime_mode": "offline_cpu_only_pure_python_stdlib",
        "optional_packages": optional_packages,
        "git": {"branch": git_branch, "head": git_head},
    }


def run_all_checks(
    *, evidence_dir: Path | None = None, simulate_expected_mismatch: bool = False
) -> dict[str, Any]:
    fixture = load_fixture()
    records = fixture["records"]
    centroids = fixture["fixed_centroids"]
    expected_assignments = list(fixture["expected_nearest_centroid_assignments"])
    if simulate_expected_mismatch:
        expected_assignments[0] = 1  # Deliberate mutation to verify non-zero exit

    actual_assignments = assign_nearest_centroids(records, centroids)
    if actual_assignments != expected_assignments:
        raise AssertionError(
            f"Fixed-centroid assignment mismatch: expected {expected_assignments}, got {actual_assignments}"
        )

    # Check group-isolated, chronological, and standard manifests
    grouped_records = generate_synthetic_grouped_records(seed=42)
    group_manifest_1 = build_deterministic_split_manifest(grouped_records, seed=42, mode="group")
    group_manifest_2 = build_deterministic_split_manifest(grouped_records, seed=42, mode="group")
    if group_manifest_1["splits"] != group_manifest_2["splits"]:
        raise AssertionError("Repeated group manifest runs diverged")

    chrono_records = [
        {"record_id": r["record_id"], "x1": r["x1"], "x2": r["x2"], "timestamp": r["timestamp"]}
        for r in records
    ]
    chrono_manifest = build_deterministic_split_manifest(chrono_records, seed=42, mode="chronological")

    # Verify negative leakage rejection
    corrupted = json.loads(json.dumps(group_manifest_1))
    corrupted["splits"]["test"].append(corrupted["splits"]["train"][0])
    leakage_rejected = False
    try:
        validate_split_manifest(grouped_records, corrupted)
    except SplitManifestError:
        leakage_rejected = True
    if not leakage_rejected:
        raise AssertionError("Overlapping record/group manifest was not rejected")

    pipeline_summary = run_bounded_pipeline(seed=42, mode="group")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "inputs.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T032",
                    "data_origin": "synthetic",
                    "pipeline_verification_only": True,
                    "literal_fixture": fixture,
                    "synthetic_grouped_records": grouped_records,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "expected_vs_actual.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T032",
                    "data_origin": "synthetic",
                    "pipeline_verification_only": True,
                    "fixed_centroid_check": {
                        "centroids": centroids,
                        "expected_assignments": expected_assignments,
                        "actual_assignments": actual_assignments,
                        "passed": True,
                    },
                    "deterministic_group_manifest": group_manifest_1,
                    "chronological_manifest": chrono_manifest,
                    "leakage_rejection_verified": leakage_rejected,
                    "bounded_kmeans_pipeline": pipeline_summary,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "tool_versions.json").write_text(
            json.dumps(collect_tool_versions(), indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "status": "passed",
        "assignments": actual_assignments,
        "group_manifest_sha256": group_manifest_1["manifest_sha256"],
        "chrono_manifest_sha256": chrono_manifest["manifest_sha256"],
        "leakage_rejected": leakage_rejected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R41-T032 offline checks.")
    parser.add_argument("--evidence-dir", type=Path, default=None)
    parser.add_argument("--simulate-expected-mismatch", action="store_true")
    args = parser.parse_args(argv)

    try:
        summary = run_all_checks(
            evidence_dir=args.evidence_dir,
            simulate_expected_mismatch=args.simulate_expected_mismatch,
        )
    except Exception as exc:
        print(f"CHECK FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print(f"CHECKS PASSED: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
