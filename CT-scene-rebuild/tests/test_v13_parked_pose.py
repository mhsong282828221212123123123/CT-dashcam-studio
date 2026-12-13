import unittest

import cv2
import numpy as np

from ct_scene.v13_live.v13_composite_range import _rendered_actor_metrics
from ct_scene.v13_live.v13_parked_pose import ParkedPoseEstimator, _cuboid, apply_confirmed_stops


class ParkedPoseTests(unittest.TestCase):
    def test_roadside_scale_and_bearing_must_agree(self):
        from ct_scene.v13_live.v13_parked_pose import fit_stationary_face

        positions = np.column_stack((np.arange(20.), np.zeros(20)))
        intrinsic = np.array([[1200., 0., 640.], [0., 1200., 480.], [0., 0., 1.]])
        scale = 1200. / (40. - positions[:, 0])
        x = 640. + 3. * scale
        boxes = np.column_stack((x - scale, 480. - scale, x + scale, 480. + .6*scale))
        args = intrinsic, positions, np.zeros(20)
        center, report = fit_stationary_face(*args, boxes)
        np.testing.assert_allclose(center, [40., -3.])
        self.assertEqual(report["inlier_fraction"], 1.)
        self.assertIsNone(fit_stationary_face(*args, np.repeat(boxes[:1], 20, axis=0)))
        boxes[:, [0, 2]] -= 3.*scale[:, None]
        self.assertIsNone(fit_stationary_face(*args, boxes))

    def test_parked_handoff_preserves_only_short_observation_gaps(self):
        from unittest.mock import patch
        from ct_scene.v13_live.v13_trajectory import bridge_parked_handoffs

        frames = {i/20: ({"a": {"model": "suv"}} if i in (0, 4, 15) else {}) for i in range(16)}
        with patch("ct_scene.v13_live.v13_trajectory._handoffs", return_value={"a": [.1, .4]}):
            bridge_parked_handoffs(frames, None, {"a"})
        self.assertTrue(frames[.1]["a"]["v13_interpolated"])
        self.assertFalse(frames[.4])

    def test_pose_reprojects_from_several_ego_positions_without_leaving_ground(self):
        intrinsic = np.array([[700., 0., 400.], [0., 700., 300.], [0., 0., 1.]])
        distortion = np.zeros(5)
        centers = np.column_stack((np.linspace(0., 7., 12), np.zeros(12), np.full(12, 1.3)))
        dims = np.array([4.5, 1.9, 1.55])
        truth = [14., -3., 0.]
        world = _cuboid(truth, .09, dims)[None, :, :]-centers[:, None, :]
        optical = world[:, :, [1, 2, 0]]*[-1., -1., 1.]
        uv = cv2.projectPoints(optical.reshape(-1, 3), np.zeros(3), np.zeros(3),
                               intrinsic, distortion)[0].reshape(12, 8, 2)
        boxes = np.column_stack((uv.min(axis=1), uv.max(axis=1)))
        estimator = ParkedPoseEstimator.__new__(ParkedPoseEstimator)
        estimator.road = {"reference_line": {"points_W_xy": [[0., 0.], [20., 0.]]}}
        estimator._views = lambda *_: {"front": (intrinsic, distortion, centers, np.zeros(12), boxes, np.ones(12))}
        p, yaw, report = estimator.estimate([15., -2.4, 0.], 0., dims, [], set(), 0., 2.)
        self.assertEqual(report["anchor_method"], "grounded_multiframe_reprojection")
        self.assertLess(report["anchor_reprojection_error"], .05)
        self.assertLess(np.linalg.norm(np.asarray(p)-truth), .3)
        self.assertEqual(p[2], 0.)
        self.assertLess(abs(yaw-.09), .17)

    def test_missing_pose_views_leave_existing_position_in_place(self):
        estimator = ParkedPoseEstimator.__new__(ParkedPoseEstimator)
        estimator._views = lambda *_: {}
        p, yaw, report = estimator.estimate([14., -2.4, 0.], .12, [4., 2., 1.5], [], set(), 0., 2.)
        self.assertEqual(p, [14., -2.4, 0.])
        self.assertEqual(yaw, .12)
        self.assertIsNone(report["anchor_reprojection_error"])

    def test_confirmed_departure_releases_the_anchor_smoothly(self):
        times = np.arange(0., 3.05, .05)
        frames = [{"time_s": float(t), "actors": [
            dict(id="subject", position_W=[2.+2*t, 0., 0.], yaw_rad=.2),
            dict(id="other", position_W=[10.+t, 1., 0.], yaw_rad=0.),
        ]} for t in times]
        apply_confirmed_stops(frames, {"subject": dict(
            start_s=0., end_s=1.2, transition_s=.8, position_W=[4.4, 0., 0.], yaw_rad=.1)})
        x = np.array([row["actors"][0]["position_W"][0] for row in frames])
        np.testing.assert_allclose(x[times <= 1.2], 4.4)
        np.testing.assert_allclose(x[times >= 2.], 2.+2*times[times >= 2.])
        self.assertLess(float(np.max(np.abs(np.diff(x))/.05)), 6.)
        self.assertEqual(frames[-1]["actors"][1]["position_W"], [13., 1., 0.])

    def test_fixed_parked_metrics_count_only_existing_render_frames(self):
        actor = dict(id="fixed", model="sedan", position_W=[4., -3., 0.], yaw_rad=.1)
        states = [dict(time_s=0., actors=[dict(actor)]), dict(time_s=.05, actors=[]),
                  dict(time_s=.10, actors=[dict(actor, ghost=True)])]
        motion, parked = _rendered_actor_metrics(states, {"fixed", "offscreen"}, None, None)
        self.assertEqual(motion["fixed"]["adjacent_pairs"], 0)
        self.assertEqual(parked["fixed"]["rendered_frames"], 2)
        self.assertEqual(parked["fixed"]["non_ghost_frames"], 1)
        self.assertEqual(parked["fixed"]["world_position_drift_m"], 0.)
        self.assertEqual(parked["fixed"]["yaw_variation_deg"], 0.)
        self.assertEqual(parked["offscreen"]["rendered_frames"], 0)
        self.assertIsNone(parked["offscreen"]["world_position_drift_m"])
