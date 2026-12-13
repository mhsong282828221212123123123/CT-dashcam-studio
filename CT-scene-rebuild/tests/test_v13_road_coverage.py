import unittest

import numpy as np

from ct_scene.v13_live.v13_side_cleanup import repeated_road_support, road_coverage


class RoadCoverageTests(unittest.TestCase):
    def test_accepts_only_repeatable_samples_with_ground_support(self):
        hits = np.array([1., 2., 4., 5., 8., 6., 6.])
        variance = np.array([.01, .01, .01, .01, .05, .03, .01])
        direct = np.array([True, True, False, False, True, False, False])
        corridor = np.array([True, False, True, True, True, True, False])
        np.testing.assert_array_equal(repeated_road_support(hits, variance, direct, corridor),
                                      [False, True, False, True, False, False, False])

    def test_measures_visible_extrapolation_over_unchanged_regions(self):
        region = np.ones((2, 3), dtype=bool)
        rear = np.array([[True, True, True], [False, False, False]])
        support = np.array([[True, False, False], [True, True, True]])
        seen = np.array([[True, True, False], [True, True, True]])
        stats = road_coverage(support, seen, {"total": region, "rear": rear, "opposing": ~region}, .25)
        self.assertEqual(stats["total"]["reference_m2"], 1.5)
        self.assertEqual(stats["total"]["valid_m2"], 1.)
        self.assertEqual(stats["rear"]["coverage"], .3333)
        self.assertEqual(stats["rear"]["unsupported_ratio"], .5)
        self.assertIsNone(stats["opposing"]["coverage"])
