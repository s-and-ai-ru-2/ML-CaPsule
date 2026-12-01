"""Literal fictional text fixture for metric pipeline checks."""

SYNTHETIC_TEXT_ROWS = (
    {"record_id": "t1", "text": "red apple", "label": 1},
    {"record_id": "t2", "text": "green apple", "label": 1},
    {"record_id": "t3", "text": "blue sky", "label": 0},
    {"record_id": "t4", "text": "dark sky", "label": 0},
    {"record_id": "t5", "text": "red fruit", "label": 1},
    {"record_id": "t6", "text": "blue cloud", "label": 0},
)

SCHEMA = ("record_id", "text", "label")
