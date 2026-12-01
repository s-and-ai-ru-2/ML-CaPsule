import unittest

from baseline import TrainingMeanBaseline, mean_absolute_error
from fixture import (
    SYNTHETIC_ROWS,
    TEST_IDS,
    TRAIN_IDS,
    VALIDATION_IDS,
)


class TrainingMeanBaselineTests(unittest.TestCase):
    def setUp(self):
        self.baseline = TrainingMeanBaseline.fit(SYNTHETIC_ROWS, TRAIN_IDS)

    def test_fit_uses_only_training_targets_and_records_ids(self):
        self.assertEqual(self.baseline.mean, 4.0)
        self.assertEqual(self.baseline.training_ids, TRAIN_IDS)

    def test_validation_and_test_predictions_and_mae_are_explicit(self):
        validation = [row for row in SYNTHETIC_ROWS if row["record_id"] in VALIDATION_IDS]
        test = [row for row in SYNTHETIC_ROWS if row["record_id"] in TEST_IDS]

        validation_predictions = self.baseline.predict(len(validation))
        test_predictions = self.baseline.predict(len(test))

        self.assertEqual(validation_predictions, (4.0,))
        self.assertEqual(test_predictions, (4.0,))
        self.assertEqual(
            mean_absolute_error(
                [row["target"] for row in validation], validation_predictions
            ),
            5.0,
        )
        self.assertEqual(
            mean_absolute_error([row["target"] for row in test], test_predictions),
            7.0,
        )

    def test_held_out_targets_are_not_read_during_fit(self):
        rows = [dict(row) for row in SYNTHETIC_ROWS]
        rows[4]["target"] = "held-out value must not be read"
        rows[5]["target"] = float("nan")

        fitted = TrainingMeanBaseline.fit(rows, TRAIN_IDS)

        self.assertEqual(fitted.mean, 4.0)

    def test_empty_or_duplicate_training_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            TrainingMeanBaseline.fit(SYNTHETIC_ROWS, ())
        with self.assertRaisesRegex(ValueError, "must be unique"):
            TrainingMeanBaseline.fit(SYNTHETIC_ROWS, ("r1", "r1"))

    def test_missing_or_malformed_training_targets_are_rejected(self):
        rows = [dict(row) for row in SYNTHETIC_ROWS]
        rows[0].pop("target")
        with self.assertRaisesRegex(ValueError, "target missing"):
            TrainingMeanBaseline.fit(rows, TRAIN_IDS)

        rows[0]["target"] = [1]
        with self.assertRaisesRegex(ValueError, "real numeric scalar"):
            TrainingMeanBaseline.fit(rows, TRAIN_IDS)

    def test_mae_rejects_empty_or_mismatched_values(self):
        with self.assertRaisesRegex(ValueError, "equal length"):
            mean_absolute_error([1], [])
        with self.assertRaisesRegex(ValueError, "at least one"):
            mean_absolute_error([], [])


if __name__ == "__main__":
    unittest.main()
