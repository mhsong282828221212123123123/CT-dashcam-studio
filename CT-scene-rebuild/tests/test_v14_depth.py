import unittest

import numpy as np

from ct_scene.v13_live.v14_depth import composite_depth
from ct_scene.v13_live.v14_ground import supported_ground, vehicle_samples


class SupportedGroundTests(unittest.TestCase):
    def test_fill_stays_inside_footprint_and_observed_gap(self):
        observed = np.zeros((12, 12), dtype=bool)
        observed[2:10, 2:10] = True
        observed[5:7, 5:7] = False
        footprint = np.zeros_like(observed)
        footprint[4:8, 4:8] = True
        inferred = supported_ground(observed, np.zeros_like(observed), footprint, .16)
        self.assertEqual(int(inferred.sum()), 4)
        self.assertFalse(bool((inferred & observed).any()))
        self.assertFalse(bool((inferred & ~footprint).any()))

    def test_sample_geometry_rotates_with_fixed_anchor(self):
        box = dict(position_W=[3., 5., 0.], yaw_rad=np.pi/2, dims_m=(4., 2., 1.))
        tires, body = vehicle_samples(box)
        np.testing.assert_allclose(tires.mean(axis=0), [3., 5.])
        self.assertAlmostEqual(np.ptp(tires[:, 1]), 2.48)
        self.assertGreater(len(body), len(tires))


class UnifiedDepthTests(unittest.TestCase):
    def test_translucent_coherent_background_preserves_actor(self):
        background = np.full((1, 3, 3), 20, dtype=np.uint8)
        model = np.full_like(background, 100)
        z = np.array([[.965, .965, .965]])
        layer = dict(rgba=np.tile([20, 20, 20, 128], (1, 3, 1)), depth=np.full((1, 3), 2.),
                     sigma=np.array([[.05, 3., .05]]), support=np.array([[0, 0, 250]]),
                     ground_depth=np.array([[0., 0., 1.]]))
        rgb, _, stats = composite_depth(background, model, z, {}, layer)
        np.testing.assert_array_equal(rgb, [[[69, 69, 69], [100, 100, 100], [20, 20, 20]]])
        self.assertEqual(stats["background_over_glb_pixels"], 1)
        self.assertEqual(stats["below_ground_glb_pixels"], 1)

    def test_coherent_background_is_sorted_between_objects(self):
        background = np.full((1, 2, 3), 25, dtype=np.uint8)
        z = np.ones((1, 2))
        layer = dict(rgba=np.tile([0, 100, 0, 128], (1, 2, 1)), depth=np.full((1, 2), 4.),
                     sigma=np.zeros((1, 2)), support=np.zeros((1, 2)), ground_depth=np.zeros((1, 2)))
        red = dict(origin=(0, 0), rgb=np.tile([1., 0., 0.], (1, 2, 1)),
                   alpha=np.ones((1, 2)), depth=np.array([[3., 5.]]))
        rgb, seen, stats = composite_depth(background, background, z, {"red": red}, layer)
        np.testing.assert_array_equal(rgb, [[[255, 0, 0], [126, 100, 0]]])
        self.assertEqual(seen, {"red": True})
        self.assertEqual(stats["background_over_object_pixels"], 1)
