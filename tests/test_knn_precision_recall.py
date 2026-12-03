"""Small, independent geometry checks; no images, network, weights or GPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/laion_face"))
import knn_precision_recall as metric


def dense_reference(real, generated, ks):
    # Deliberately use direct differences, independent of the production cdist/top-k algorithm.
    rr = ((real[:, None] - real[None, :]) ** 2).sum(axis=2)
    gg = ((generated[:, None] - generated[None, :]) ** 2).sum(axis=2)
    cross = ((generated[:, None] - real[None, :]) ** 2).sum(axis=2)
    np.fill_diagonal(rr, np.inf)
    np.fill_diagonal(gg, np.inf)
    result = {}
    for k in ks:
        real_radii = np.sort(rr, axis=1)[:, k - 1]
        generated_radii = np.sort(gg, axis=1)[:, k - 1]
        result[k] = {"precision": np.any(cross <= real_radii[None], axis=1).mean(),
                     "recall": np.any(cross <= generated_radii[:, None], axis=0).mean()}
    return result


class PrecisionRecallGeometryTests(unittest.TestCase):
    def test_identical_collections_and_row_order(self):
        real = np.random.default_rng(9).normal(size=(15, 4))
        for k, score in metric.precision_recall(real, real[::-1], [3, 5, 10], 4).items():
            self.assertEqual(score, {"precision": 1., "recall": 1.})

    def test_separated_collections(self):
        real = np.arange(8, dtype=float)[:, None]
        self.assertEqual(metric.precision_recall(real, real + 1000, [3], 2)[3],
                         {"precision": 0., "recall": 0.})

    def test_narrow_subset_has_high_precision_and_low_recall(self):
        real = np.array([0, .1, .2, .3, 100, 100.1, 100.2, 100.3])[:, None]
        score = metric.precision_recall(real, real[:4], [3], 2)[3]
        self.assertEqual(score, {"precision": 1., "recall": .5})

    def test_self_exclusion_is_by_index_and_zero_distance_neighbors_remain(self):
        points = np.array([[0.], [0.], [2.], [10.]])
        radii = metric.knn_squared_radii(points, [1, 2], 2)
        np.testing.assert_array_equal(radii, [[0., 4.], [0., 4.], [4., 4.], [64., 100.]])
        # k=1 for a distinct point must not choose itself and return radius zero.
        np.testing.assert_array_equal(metric.knn_squared_radii(np.array([[0.], [3.], [8.]]), [1], 1),
                                      [[9.], [9.], [25.]])

    def test_closed_hypersphere_boundary(self):
        real = np.array([[0.], [2.]])
        generated = np.array([[4.], [6.]])
        self.assertEqual(metric.precision_recall(real, generated, [1], 1)[1],
                         {"precision": .5, "recall": .5})

    def test_chunked_matches_independent_dense_for_unequal_sizes_and_multiple_k(self):
        rng = np.random.default_rng(412)
        real, generated = rng.normal(size=(17, 7)), rng.normal(size=(23, 7)) + .3
        expected = dense_reference(real, generated, [3, 5, 10])
        for size in (1, 4, 16, 100):
            self.assertEqual(metric.precision_recall(real, generated, [3, 5, 10], size), expected)

    def test_distance_blocks_are_bounded(self):
        rng = np.random.default_rng(0)
        original = metric.squared_distances
        seen = []

        def bounded(left, right):
            seen.append((len(left), len(right)))
            self.assertLessEqual(len(left), 3)
            self.assertLessEqual(len(right), 3)
            return original(left, right)

        with patch.object(metric, "squared_distances", side_effect=bounded):
            metric.precision_recall(rng.normal(size=(11, 2)), rng.normal(size=(13, 2)), [3], 3)
        self.assertTrue(seen)

    def test_close_large_vectors_and_zero_vectors(self):
        points = np.array([[1e8], [1e8 + 1], [1e8 + 2]])
        np.testing.assert_array_equal(metric.knn_squared_radii(points, [1], 2), np.ones((3, 1)))
        self.assertEqual(metric.precision_recall(np.zeros((4, 2)), np.zeros((5, 2)), [3], 2)[3],
                         {"precision": 1., "recall": 1.})

    def test_invalid_features_parameters_and_radii(self):
        valid = np.zeros((4, 2))
        for bad in (np.zeros((0, 2)), np.zeros((4, 0)), np.zeros(4),
                    [[np.nan, 1]], [[np.inf, 0]], [[1j, 2]], [["1", "2"]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metric.precision_recall(bad, valid, [1])
        for ks in ([], [0], [4], [1, 1], [1.5], [True]):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                metric.precision_recall(valid, valid, ks)
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                metric.precision_recall(valid, valid, [1], size)
        with self.assertRaises(ValueError):
            metric.precision_recall(valid, np.zeros((4, 3)), [1])
        for radii in (np.zeros((3, 1)), np.full((4, 1), -1), np.full((4, 1), np.inf)):
            with self.assertRaises(ValueError):
                metric.precision_recall(valid, valid, [1], real_radii=radii)


class PairedSubsampleTests(unittest.TestCase):
    def test_same_selected_ids_across_conditions_and_fixed_full_reference(self):
        real = np.arange(8, dtype=float)[:, None]
        features = {"base": real[:6], "modified": real[1:7][::-1]}
        ids = {"base": [10, 20, 30, 40, 50, 60], "modified": [70, 60, 50, 40, 30, 20]}
        original = metric.precision_recall
        observed = []

        def record(reference, subset, *args):
            np.testing.assert_array_equal(reference, real)
            observed.append(subset.copy())
            return original(reference, subset, *args)

        with patch.object(metric, "precision_recall", side_effect=record):
            result = metric.paired_subsamples(real, features, ids, {"base": "base", "modified": "base"},
                                              [1], repeats=4, fraction=.8, seed=18, chunk_size=2)
        self.assertEqual(result["common_base_prompt_ids"], [20, 30, 40, 50, 60])
        for repeat, draw in enumerate(result["draws"]):
            selected = draw["base_prompt_ids"]
            self.assertEqual(len(selected), 4)
            self.assertEqual(len(set(selected)), 4)
            for offset, condition in enumerate(sorted(features)):
                np.testing.assert_array_equal(observed[2 * repeat + offset],
                                              features[condition][[ids[condition].index(i) for i in selected]])
        again = metric.paired_subsamples(real, features, ids, {"base": "base", "modified": "base"},
                                         [1], 4, .8, 18, 2)
        self.assertEqual(result, again)
        for row in result["scores"]:
            self.assertEqual(row["n_real"], 8)
            if row["condition"] == "base":
                self.assertEqual(row["delta_precision"], 0.)
                self.assertEqual(row["delta_recall"], 0.)

    def test_invalid_pairing_and_insufficient_common_samples(self):
        real = np.arange(8.)[:, None]
        for ids in ({"a": [1, 1, 2, 3, 4, 5, 6, 7]}, {"a": list(range(7))}):
            with self.assertRaises(ValueError):
                metric.paired_subsamples(real, {"a": real}, ids, {"a": "a"}, [1])
        with self.assertRaises(ValueError):
            metric.paired_subsamples(real, {"a": real}, {"a": list(range(8))}, {"a": "missing"}, [1])
        with self.assertRaises(ValueError):
            metric.paired_subsamples(real, {"a": real[:3]}, {"a": [1, 2, 3]}, {"a": "a"}, [3])


if __name__ == "__main__":
    unittest.main()
