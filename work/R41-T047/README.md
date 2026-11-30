# Evidence Bundle — R41-T047

> **Coursework Evidence Only:** Keep `work/R41-T047/` in the coursework PR to `s-and-ai-ru-2/ML-CaPsule`, and remove `work/R41-T047/` before any later upstream PR to `Niketkumardheeryan/ML-CaPsule`.

## Summary

- **Task:** `R41-T047` — Breast cancer Wisconsin – feature selection (configuration reproducibility)
- **Student:** Khyati Chandrakar (`2601010186`)
- **Data provenance:** Synthetic 8-row fixture (`course-labs/r41-t047/fixture.csv`), explicitly labelled as pipeline verification only (not real UCI Breast Cancer Wisconsin observations).

## Checks & Artifacts

- [`run_output.txt`](./run_output.txt): Verbatim output of `python3 -m unittest discover -s course-labs/r41-t047 -p "test_*.py" -v` (`Ran 7 tests`, `OK`).
- [`pipeline_output.json`](./pipeline_output.json): Structured output of `python3 course-labs/r41-t047/pipeline.py` (SHA-256 config digest, selected features `["x1"]`, splits, predictions, finite losses, recorded & runtime environment versions).
- [`failure_check.txt`](./failure_check.txt): Verbatim output of `R41_T047_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t047 -p "test_*.py" -v` (`FAILED (failures=1)`, `EXIT_CODE=1`).
- [`results.json`](./results.json): Inputs, expected vs. actual assertions, and exact tool versions (`Python 3.14.7`, `git 2.54.0`, `Darwin 27.2.0 arm64`).
