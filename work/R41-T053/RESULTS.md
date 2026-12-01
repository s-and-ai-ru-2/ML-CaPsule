# R41-T053 verification record

**Input:** `inputs.json` contains the six-row synthetic formula fixture, explicit split IDs, and expected baseline outputs.

**Expected:** Training-only mean `4.0`; validation prediction/MAE `4.0`/`5.0`; test prediction/MAE `4.0`/`7.0`. Malformed or absent training targets fail; held-out targets do not affect fitting.

**Actual:** Passed all 6 tests. The fitted mean was `4.0`; validation prediction/MAE were `4.0`/`5.0`; test prediction/MAE were `4.0`/`7.0`. Replacing held-out targets with invalid text and NaN did not alter fitting. The check reports `Ran 6 tests` and exits successfully.

**Tool versions:** Python 3.15.2 (CPython), standard-library `unittest`; macOS 27.2.1 arm64. No third-party packages.
