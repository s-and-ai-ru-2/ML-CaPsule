# R41-T052 verification record

**Input:** `inputs.json` records the six-row synthetic formula fixture and expected exact manifest; additional group/user/time leakage cases are in `course-labs/r41-t052/test_manifest.py`.

**Expected:** Stable exact train/validation/test membership; reject incomplete, unknown, and overlapping IDs, cross-split group/user values, and non-chronological times.

**Actual:** Passed all 7 tests. Two manifest builds matched the exact split IDs. Invalid coverage, unknown/overlapping IDs, group/user crossing, missing metadata, non-chronological times, and mixed time-zone awareness were rejected. The check reports `Ran 7 tests` and exits successfully.

**Tool versions:** Python 3.15.2 (CPython), standard-library `unittest`; macOS 27.2.1 arm64. No third-party packages.
