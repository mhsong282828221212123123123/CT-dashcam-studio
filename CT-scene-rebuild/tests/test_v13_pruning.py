import unittest

import numpy as np

from ct_scene.v13_live.v13_side_cleanup import (
    floater_candidates, object_seed_mask, object_surface_votes, splat_neighborhood,
    within_road_psnr_budget,
)


class FloaterTests(unittest.TestCase):
    def test_removes_unsupported_and_masked_splats_but_preserves_protected_geometry(self):
        confidence, candidates, removed = floater_candidates(
            multiview=np.array([.2, .85, .2, .6, .2]),
            temporal=np.array([.25, .85, .25, .55, .25]),
            neighbors=np.array([1, 6, 1, 5, 1]),
            distance=np.array([1., .15, 1., .10, 1.]),
            scale=np.array([.5, .35, .50, .22, .5]),
            anisotropy=np.array([2., 1.2, 2., 1.2, 2.]),
            height=np.array([1.8, 1.5, 2., .2, 2.]),
            opacity=np.array([.36, .80, .50, .70, .001]),
            hits=np.array([0, 0, 4, 3, 0]), visible=np.array([4, 8, 9, 7, 4]),
            protected=np.array([False, False, True, False, False]),
        )
        np.testing.assert_array_equal(candidates, [True, False, False, True, False])
        np.testing.assert_array_equal(removed, candidates)
        self.assertGreater(confidence[1], confidence[0])

    def test_neighbors_and_nearest_surface_are_separate_evidence(self):
        xyz = np.array([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.], [3., 0., 1.]])
        neighbors, distance = splat_neighborhood(xyz, np.array([True, False, False, False]))
        np.testing.assert_array_equal(neighbors, [2, 2, 2, 0])
        np.testing.assert_allclose(distance[:3], [0, .1, .2])
        self.assertGreater(distance[3], 3.)

    def test_mask_votes_apply_at_observed_depth(self):
        xyz = np.array([[0., 0., 8.], [0., 0., 15.]])
        view = dict(R_w2c_np=np.eye(3), C_W=np.zeros(3), K_np=np.eye(3),
                    gs_exclude_np=np.ones((1, 1), dtype=bool),
                    depth_metric_f16=np.array([[8.]], dtype=np.float16))
        clear = dict(view, gs_exclude_np=np.zeros((1, 1), dtype=bool))
        hits, visible = object_surface_votes(xyz, [view, clear])
        np.testing.assert_array_equal(hits, [1, 0])
        np.testing.assert_array_equal(visible, [2, 0])
        np.testing.assert_array_equal(object_seed_mask(xyz, [view, view]), [True, False])

    def test_post_pruning_road_quality_budget_includes_exact_tolerance(self):
        self.assertTrue(within_road_psnr_budget(15.175, 14.975))
        self.assertFalse(within_road_psnr_budget(15.175, 14.974))
        self.assertFalse(within_road_psnr_budget(15.175, None))
