# Verification Evidence — R41-T031

- **Task:** `R41-T031` (`sklearn digits – PCA + SVM` bounded projection & schema validation component)
- **Branch:** `R41-T031`
- **Pipeline Verification Notice:** All inputs and metrics in this directory are **synthetic** and verify pipeline behavior only; they are not real `sklearn.datasets.load_digits`, real-world, or clinical performance evidence.
- **Upstream Cleanup Note:** Per task instructions, remove `work/R41-T031/` from any later upstream branch while keeping it on the organization fork PR branch `R41-T031` for review.

## Saved Evidence Artifacts

- [`inputs.json`](inputs.json): Literal 4-point collinear fixture (`(-2,-2), (-1,-1), (1,1), (2,2)`), negative schema failure cases, and fixed-seed (`seed=42`) synthetic `train`/`validation`/`test` split inputs.
- [`expected_vs_actual.json`](expected_vs_actual.json): Structured expected-vs-actual outputs for schema checks, collinear PCA projection/reconstruction (both `+` and `-` component signs), synthetic PCA+SVM separation check, `unittest` exit code, and deliberate expected-mismatch non-zero exit verification.
- [`tool_versions.json`](tool_versions.json): Offline Python runtime (`3.14.7`), CPU/OS platform, optional package availability (`pure stdlib used`), and git revision metadata.
- [`check_run_output.txt`](check_run_output.txt): Captured output from `python3 -m unittest discover -s course-labs/r41-t031 -p "test_*.py" -v` (`Ran 15 tests`, exit `0`) and `python3 course-labs/r41-t031/run_checks.py --simulate-expected-mismatch` (exit `1`).
