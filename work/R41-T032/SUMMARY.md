# Verification Evidence — R41-T032

- **Task:** `R41-T032` (`Seeds (UCI) – k-means` deterministic split manifest & fixed-centroid verification)
- **Branch:** `R41-T032`
- **Pipeline Verification Notice:** All inputs and metrics in this directory are **synthetic** and verify pipeline behavior only; they are not real UCI Seeds data, real-world, or clinical performance evidence.
- **Upstream Cleanup Note:** Per task instructions, remove `work/R41-T032/` from any later upstream branch while keeping it on the organization fork PR branch `R41-T032` for review.

## Saved Evidence Artifacts

- [`inputs.json`](inputs.json): Literal 6-point fixture `(0,0),(0,1),(1,0),(5,5),(5,6),(6,5)` with fixed centroids `(0,0),(5,5)`, plus deterministic grouped synthetic fixture (`seed=42`).
- [`expected_vs_actual.json`](expected_vs_actual.json): Nearest-centroid assignments `[0, 0, 0, 1, 1, 1]`, group-isolated and chronological split manifests, leakage rejection verification, and train-only `BoundedKMeans` results.
- [`tool_versions.json`](tool_versions.json): Offline Python runtime (`3.14.7`), CPU/OS platform, optional package availability (`pure stdlib used`), and git revision metadata.
- [`check_run_output.txt`](check_run_output.txt): Captured output from `unittest` (`Ran 9 tests`, exit `0`), `run_checks.py` (exit `0`), and `--simulate-expected-mismatch` (exit `1`).
