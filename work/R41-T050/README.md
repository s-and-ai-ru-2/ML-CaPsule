# Evidence Bundle — R41-T050

> **Coursework Evidence Only:** Keep `work/R41-T050/` in the coursework PR to `s-and-ai-ru-2/ML-CaPsule`, and remove `work/R41-T050/` before any later upstream PR to `Niketkumardheeryan/ML-CaPsule`.

## Summary

- **Task:** `R41-T050` — Indian rainfall – EDA (saved-pipeline interface & schema validation)
- **Student:** Khyati Chandrakar (`2601010186`)
- **Data provenance:** 10-row consecutive daily synthetic fixture (`course-labs/r41-t050/fixture.csv`, IDs `d1..d10`, values `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`), explicitly labelled as pipeline verification only (not real Indian rainfall data).

## Checks & Artifacts

- [`run_output.txt`](./run_output.txt): Verbatim output of `python3 -m unittest discover -s course-labs/r41-t050 -p "test_*.py" -v` (`Ran 5 tests`, `OK`).
- [`pipeline_output.json`](./pipeline_output.json): Structured JSON output of `python3 course-labs/r41-t050/pipeline.py` (JSON artifact save/reload equivalence `max_before_after_diff=0.0`, standalone inference without training data or credentials).
- [`failure_check.txt`](./failure_check.txt): Verbatim output of `R41_T050_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t050 -p "test_*.py" -v` (`FAILED (failures=1)`, `EXIT_CODE=1`).
- [`results.json`](./results.json): Inputs, expected vs. actual assertions, and exact tool versions (`Python 3.14.7`, `git 2.54.0`, `Darwin 27.2.0 arm64`).
