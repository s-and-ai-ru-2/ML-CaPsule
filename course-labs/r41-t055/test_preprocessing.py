import math
import unittest

from clustering import assign_nearest_centroid
from fixture import CENTROIDS, SYNTHETIC_POINTS, TEST_IDS, TRAIN_IDS, VALIDATION_IDS
from preprocessing import fit_standardizer


FEATURES = tuple((point["x1"], point["x2"]) for point in SYNTHETIC_POINTS)


class FittedPreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.scaler = fit_standardizer(SYNTHETIC_POINTS)

    def test_literal_fixture_and_split_are_stable(self):
        self.assertEqual(
            FEATURES,
            ((0, 0), (0, 1), (1, 0), (5, 5), (5, 6), (6, 5)),
        )
        self.assertEqual(TRAIN_IDS, ("c1", "c2", "c3", "c4"))
        self.assertEqual(VALIDATION_IDS, ("c5",))
        self.assertEqual(TEST_IDS, ("c6",))

    def test_scaler_parameters_are_fit_from_training_rows_only(self):
        self.assertEqual(self.scaler.means, (1.5, 1.5))
        self.assertEqual(self.scaler.scales, (math.sqrt(4.25), math.sqrt(4.25)))
        self.assertEqual(self.scaler.training_ids, TRAIN_IDS)

    def test_transform_reuses_parameters_and_returns_float64_two_column_shape(self):
        before = (self.scaler.means, self.scaler.scales)
        batch = self.scaler.transform(FEATURES)

        self.assertEqual(batch.shape, (6, 2))
        self.assertEqual(batch.dtype, "float64")
        self.assertEqual(batch.values.typecode, "d")
        self.assertEqual(
            batch.rows()[0],
            (-1.5 / math.sqrt(4.25), -1.5 / math.sqrt(4.25)),
        )
        self.assertEqual(
            batch.rows()[4],
            (3.5 / math.sqrt(4.25), 4.5 / math.sqrt(4.25)),
        )
        self.assertEqual((self.scaler.means, self.scaler.scales), before)

    def test_fit_rejects_held_out_ids_in_the_training_partition(self):
        with self.assertRaisesRegex(ValueError, "exactly the fixture's training IDs"):
            fit_standardizer(SYNTHETIC_POINTS, TRAIN_IDS + VALIDATION_IDS)

    def test_fit_does_not_read_held_out_feature_values(self):
        rows = [dict(point) for point in SYNTHETIC_POINTS]
        rows[4]["x1"] = "held-out value must not be read"
        rows[5]["x2"] = [999]

        scaler = fit_standardizer(rows)

        self.assertEqual(scaler.means, self.scaler.means)

    def test_invalid_point_shapes_and_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly two features"):
            self.scaler.transform([(1,)])
        with self.assertRaisesRegex(ValueError, "real numeric scalars"):
            self.scaler.transform([("one", 1)])

    def test_fixed_centroids_assign_the_six_points_as_expected(self):
        self.assertEqual(
            assign_nearest_centroid(FEATURES, CENTROIDS),
            (0, 0, 0, 1, 1, 1),
        )


if __name__ == "__main__":
    unittest.main()
