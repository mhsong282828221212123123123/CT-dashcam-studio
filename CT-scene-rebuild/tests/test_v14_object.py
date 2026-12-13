import tempfile
import unittest
from pathlib import Path

import numpy as np

from ct_scene.v13_live.v14_object import chase_cameras, composite_object, instance_mask, surface_seeds


class ObjectGaussianTests(unittest.TestCase):

    def test_secondary_matches_need_continuity(self):
        from ct_scene.v13_live.v14_views import track_support

        sparse = [{"time_s": time} for time in (0., .2, 1.1, 1.3)]
        self.assertEqual(track_support(sparse), [])
        continuous = [{"time_s": time} for time in (.2, .4, .6, .8)]
        self.assertEqual(track_support(continuous + [{"time_s": 3.}]), continuous)

    def test_projected_box_matching(self):
        from ct_scene.v13_live.v14_views import box_iou

        self.assertAlmostEqual(box_iou([0, 0, 100, 100], [20, 0, 120, 100]), 2 / 3)
        self.assertEqual(box_iou([0, 0, 100, 100], [105, 0, 205, 100]), 0.)


    def test_chase_projection(self):
        style = dict(camera_eye=[-30, 0, 10], camera_target=[0, 0, 0], camera_zoom=1.)
        states = [dict(ego_position_W=[5, 0, 0], ego_yaw_rad=0.)]
        k, views = chase_cameras(states, style, np.array([5, 0, 0]), 0.)
        p = k @ views[0, :3, 3]
        np.testing.assert_allclose(p[:2]/p[2], [640, 360], atol=.001)

    def test_seed_on_surface(self):
        triangle = np.zeros((3, 9))
        triangle[1, 0] = triangle[2, 1] = 1.
        seeds = surface_seeds(triangle, 100)
        self.assertTrue(np.all(seeds[:, :2].sum(axis=1) <= 1.))
        self.assertTrue(np.all(seeds[:, 2] == 0.))

    def test_occlusion_and_premultiplied_alpha(self):
        canvas = np.full((2, 2, 3), 100, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            patch = Path(folder) / "patch.npz"
            np.savez(patch, origin=[0, 1], rgb=np.full((1, 2, 3), .5),
                     alpha=np.full((1, 2), .5), depth=np.full((1, 2), 20.))
            composite_object(canvas, np.array([[1., 1.], [.95, 1.]]), patch)
        self.assertEqual(canvas[:, :, 0].tolist(), [[100, 100], [100, 177]])

    def test_wrong_vehicle_is_rejected(self):
        from unittest.mock import Mock

        session = Mock()
        session.get_inputs.return_value = [Mock()]
        detections = np.zeros((1, 116, 1), np.float32)
        detections[0, :4, 0] = [50, 50, 70, 70]
        detections[0, 6, 0] = 1.
        session.run.return_value = detections, np.zeros((1, 32, 160, 160))
        image = np.zeros((300, 300, 3), np.uint8)
        self.assertIsNone(instance_mask(session, image, [50, 50, 250, 250]))
