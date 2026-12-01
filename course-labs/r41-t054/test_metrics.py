import unittest

from fixture import SCHEMA, SYNTHETIC_TEXT_ROWS
from metrics import binary_precision_recall, mean_absolute_error


class EvaluationMetricTests(unittest.TestCase):
    def test_literal_fictional_text_fixture_matches_schema(self):
        self.assertEqual(SCHEMA, ("record_id", "text", "label"))
        self.assertEqual(
            [row["record_id"] for row in SYNTHETIC_TEXT_ROWS],
            ["t1", "t2", "t3", "t4", "t5", "t6"],
        )
        self.assertEqual(
            [row["text"] for row in SYNTHETIC_TEXT_ROWS],
            [
                "red apple",
                "green apple",
                "blue sky",
                "dark sky",
                "red fruit",
                "blue cloud",
            ],
        )
        self.assertEqual([row["label"] for row in SYNTHETIC_TEXT_ROWS], [1, 1, 0, 0, 1, 0])

    def test_given_binary_example_uses_positive_class_one(self):
        result = binary_precision_recall([1, 1, 0, 0], [1, 0, 1, 0])

        self.assertEqual(result.precision, 0.5)
        self.assertEqual(result.recall, 0.5)
        self.assertEqual(
            (
                result.true_positives,
                result.false_positives,
                result.false_negatives,
            ),
            (1, 1, 1),
        )
        self.assertEqual(result.averaging, "binary")
        self.assertEqual(result.positive_label, 1)
        self.assertEqual(result.zero_division, 0.0)

    def test_zero_denominators_return_zero(self):
        no_positives = binary_precision_recall([0, 0], [0, 0])
        no_predicted_positives = binary_precision_recall([1, 0], [0, 0])

        self.assertEqual((no_positives.precision, no_positives.recall), (0.0, 0.0))
        self.assertEqual(
            (no_predicted_positives.precision, no_predicted_positives.recall),
            (0.0, 0.0),
        )

    def test_given_regression_example_returns_two_thirds_mae(self):
        result = mean_absolute_error([1, 2, 3], [1, 3, 2])

        self.assertAlmostEqual(result, 2 / 3)

    def test_metrics_reject_empty_mismatched_and_non_binary_inputs(self):
        with self.assertRaisesRegex(ValueError, "at least one label"):
            binary_precision_recall([], [])
        with self.assertRaisesRegex(ValueError, "equal length"):
            binary_precision_recall([1], [])
        with self.assertRaisesRegex(ValueError, "binary integers"):
            binary_precision_recall([1, 2], [1, 0])
        with self.assertRaisesRegex(ValueError, "binary integers"):
            binary_precision_recall([1.0], [1])

    def test_mae_rejects_empty_mismatched_and_non_finite_inputs(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            mean_absolute_error([], [])
        with self.assertRaisesRegex(ValueError, "equal length"):
            mean_absolute_error([1], [])
        with self.assertRaisesRegex(ValueError, "finite"):
            mean_absolute_error([float("inf")], [1])


if __name__ == "__main__":
    unittest.main()
