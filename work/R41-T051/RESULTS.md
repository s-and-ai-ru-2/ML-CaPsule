# R41-T051 verification record

**Input:** `inputs.json` records the literal six-row synthetic formula fixture, schema, split IDs, and invalid cases.

**Expected:** Valid fixture returns no issues. Missing IDs/fields, text and tensor-like numeric values, booleans, non-finite values, non-mapping rows, and duplicate IDs produce explicit record/field/reason issues. No rows are silently removed.

**Actual:** Passed all 5 tests. The validator returned no issues for all six fixture rows; each malformed case returned the expected field-specific issue, including duplicate ID row context. The check reports `Ran 5 tests` and exits successfully.

**Tool versions:** Python 3.15.2 (CPython), standard-library `unittest`; macOS 27.2.1 arm64. No third-party packages.
