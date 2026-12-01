import unittest

from fixture import SCHEMA, SPLIT_IDS, SYNTHETIC_ROWS
from validator import ValidationIssue, validate_records


class ValidateRecordsTests(unittest.TestCase):
    def test_literal_fixture_matches_schema_and_split_contract(self):
        self.assertEqual(SCHEMA, ("record_id", "x1", "x2", "target"))
        self.assertEqual(
            [row["target"] for row in SYNTHETIC_ROWS],
            [2 * row["x1"] + 1 for row in SYNTHETIC_ROWS],
        )
        self.assertEqual(
            set(SPLIT_IDS["train"] + SPLIT_IDS["validation"] + SPLIT_IDS["test"]),
            {row["record_id"] for row in SYNTHETIC_ROWS},
        )
        self.assertEqual(validate_records(SYNTHETIC_ROWS), ())

    def test_missing_identifier_is_reported_with_row_context(self):
        issues = validate_records(
            [{"x1": 0, "x2": 1, "target": 1}]
        )

        self.assertEqual(
            issues,
            (
                ValidationIssue(
                    "<row 1>", "record_id", "must be a non-empty string"
                ),
            ),
        )

    def test_missing_fields_and_malformed_numeric_text_and_tensor_values(self):
        issues = validate_records(
            [
                {"record_id": "bad-text", "x1": "one", "x2": True, "target": 2},
                {"record_id": "bad-tensor", "x1": [1.0], "x2": 1, "target": 3},
                {"record_id": "missing", "x1": 1, "target": 3},
            ]
        )

        self.assertEqual(
            [(issue.record_id, issue.field) for issue in issues],
            [
                ("bad-text", "x1"),
                ("bad-text", "x2"),
                ("bad-tensor", "x1"),
                ("missing", "x2"),
            ],
        )
        self.assertTrue(all(issue.reason for issue in issues))

    def test_non_finite_numbers_and_non_mapping_rows_are_reported(self):
        issues = validate_records(
            [
                {"record_id": "infinite", "x1": float("inf"), "x2": 1, "target": 3},
                ("not", "a", "record"),
            ]
        )

        self.assertEqual(
            [(issue.record_id, issue.field) for issue in issues],
            [("infinite", "x1"), ("<row 2>", "<record>")],
        )

    def test_duplicate_ids_are_reported_instead_of_deduplicated(self):
        duplicate = {"record_id": "r1", "x1": 8, "x2": 1, "target": 17}
        issues = validate_records([SYNTHETIC_ROWS[0], duplicate])

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].record_id, "r1")
        self.assertEqual(issues[0].field, "record_id")
        self.assertIn("first seen at row 1", issues[0].reason)


if __name__ == "__main__":
    unittest.main()
