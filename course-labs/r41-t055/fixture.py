"""Literal, deterministic synthetic points and their fixed split."""

SYNTHETIC_POINTS = (
    {"record_id": "c1", "x1": 0, "x2": 0},
    {"record_id": "c2", "x1": 0, "x2": 1},
    {"record_id": "c3", "x1": 1, "x2": 0},
    {"record_id": "c4", "x1": 5, "x2": 5},
    {"record_id": "c5", "x1": 5, "x2": 6},
    {"record_id": "c6", "x1": 6, "x2": 5},
)

TRAIN_IDS = ("c1", "c2", "c3", "c4")
VALIDATION_IDS = ("c5",)
TEST_IDS = ("c6",)
CENTROIDS = ((0.0, 0.0), (5.0, 5.0))
