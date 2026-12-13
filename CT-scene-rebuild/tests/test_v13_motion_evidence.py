from collections import Counter
import unittest

import cv2
import numpy as np

from ct_scene.v13_live.v13_motion_evidence import (
    ImageMotionEstimator,
    _contact_residual,
    _flow,
    _road_model,
    _warp,
    summarize_motion,
)


def _row(t, score=.3, velocity=.025, camera="front"):
    return dict(start_s=t, end_s=t+.5, motion_score=score, residual_body_per_s=velocity,
                residual_vector_body=[velocity*.5, 0.], residual_px=velocity*30,
                road_error_px=.5, camera=camera)


def _series(scores):
    return [_row(.65*i + delay, *values) for i, values in enumerate(scores) for delay in (0., .14)]


STILL = (.3, .025)
MOVING = (3.4, .35)


class MotionEvidenceTests(unittest.TestCase):
    def test_moving_ego_tracks_a_parked_road_contact(self):
        intrinsic = np.array([[500., 0., 144.], [0., 500., 105.], [0., 0., 1.]])
        translation = np.array([.05, 0., .08])
        homography = intrinsic @ (np.eye(3)+np.outer(translation, [0., 1., 0.])) @ np.linalg.inv(intrinsic)
        image = np.zeros((240, 320), np.uint8)
        rng = np.random.default_rng(37)
        for x, y in rng.integers([18, 124], [290, 220], (150, 2)):
            cv2.rectangle(image, (x, y), (x+3, y+3), int(rng.integers(65, 255)), -1)
        second = cv2.warpPerspective(image, homography, (320, 240))
        pts, tracked = _flow(image, second, np.full_like(image, 255), 150, 5)
        assert len(pts) > 50
        model, rotation, error, _ = _road_model(pts, tracked, intrinsic)
        assert error < 1.2
        assert rotation is not None
        feet = np.array([[105., 181.], [141., 194.], [152., 212.]])
        residual, _, _ = _contact_residual(feet, _warp(feet, homography), model, rotation, np.full(3, .14))
        assert np.max(np.linalg.norm(residual, axis=1)) < .7


    def test_parked_depth_drift_and_body_parallax_do_not_imply_movement(self):
        road = np.array([[1., 0., 18.], [0., 1., 3.], [0., 0., 1.]])
        source = np.array([[22., 30.], [31., 34.], [44., 36.]])
        fraction = np.array([.08, .2, .32])
        target = source+np.array([18., 3.])/(1.-fraction[:, None])
        residual, _, _ = _contact_residual(source, target, road, np.eye(3), fraction)
        np.testing.assert_allclose(residual, 0., atol=1e-8)
        evidence = summarize_motion({"front": _series([STILL]*6)}, Counter(), {"front": (0., 4.)})
        assert evidence["stationary_evidence"] >= .85
        assert evidence["dynamic_evidence"] == 0.


    def test_genuine_motion_is_residual_to_ground_and_body(self):
        source = np.array([[22., 30.], [31., 34.], [44., 36.]])
        road = np.array([[1., 0., 15.], [0., 1., 0.], [0., 0., 1.]])
        target = _warp(source, road)+[3., -10.]
        residual, _, _ = _contact_residual(source, target, road, np.eye(3), np.full(3, .22))
        np.testing.assert_allclose(residual[:, 1], -10.)


    def test_coherent_slow_motion_across_time_is_preserved(self):
        result = summarize_motion({"front": _series([(2.25, .125)]*5)}, Counter(), {"front": (0., 3.3)})
        assert result["dynamic_evidence"] >= .8
        assert result["stationary_evidence"] == 0.


    def test_temporary_stop_with_movement_on_both_sides(self):
        rows = _series([MOVING]*3+[STILL]*4+[MOVING]*3)
        result = summarize_motion({"front": rows}, Counter(), {"front": (0., 6.5)})
        assert result["dynamic_evidence"] >= .8
        assert len(result["confirmed_stop_spans"]) == 1
        assert 3.8 < result["departure_s"] < 5.1


    def test_stop_then_departure_keeps_both_spans(self):
        rows = _series([STILL]*5+[MOVING]*4)
        result = summarize_motion({"front": rows}, Counter(), {"front": (0., 6.)})
        assert result["dynamic_evidence"] >= .8
        assert 2.9 < result["departure_s"] < 3.8
        assert result["confirmed_stop_spans"][0][0] == 0.


    def test_handoff_does_not_mix_flow_and_unobserved_tail_reduces_confidence(self):
        rows = _series([STILL]*5)
        result = summarize_motion({"front": rows}, Counter(unsupported_camera_calibration=6),
                                  {"front": (0., 3.), "back": (5., 14.)})
        assert result["stationary_evidence"] < .5
        assert result["uncovered_span_s"] > 7.
        estimator = ImageMotionEstimator.__new__(ImageMotionEstimator)
        estimator.calibration = {"front": ()}
        front = {"camera_id": "front", "frame_id": "one"}
        side = {"camera_id": "right_repeater", "frame_id": "two"}
        assert estimator.measure_pair(front, side, set(), 1.6) == "unsupported_camera_calibration"


    def test_occlusion_cannot_produce_stationary_evidence(self):
        estimator = ImageMotionEstimator.__new__(ImageMotionEstimator)
        estimator._gray = lambda _: np.full((100, 130), 40, np.uint8)
        box = np.array([10., 8., 100., 90.])
        estimator.tracks = {"a": [{"local_track_id": "occluder", "bbox_xyxy": box}], "b": []}
        assert estimator._wheel_matches("a", "b", box, box, {"subject"}) == (None, "occluded_contact")
        result = summarize_motion({}, Counter(occluded_contact=8), {"front": (0., 3.)})
        assert result["stationary_evidence"] == 0
        assert result["uncertainty_reason"] == "no_reliable_same_camera_image_pairs"


    def test_textureless_road_has_no_reprojection_model(self):
        image = np.full((100, 120), 125, np.uint8)
        points, matched = _flow(image, image, np.full_like(image, 255), 80, 5)
        assert not len(points)
        assert _road_model(points, matched, np.eye(3)) is None


    def test_night_contact_with_read_noise_has_no_classification_vote(self):
        estimator = ImageMotionEstimator.__new__(ImageMotionEstimator)
        rng = np.random.default_rng(4)
        image = rng.integers(3, 10, (100, 130), dtype=np.uint8)
        estimator._gray = lambda _: image
        estimator.tracks = {"a": [], "b": []}
        box = np.array([8., 10., 90., 90.])
        assert estimator._wheel_matches("a", "b", box, box, {"subject"}) == (None, "low_contact_contrast")
        result = summarize_motion({}, Counter(low_contact_contrast=9), {"front": (0., 5.)})
        assert result["image_motion_residual"] is None
        assert result["dynamic_evidence"] == 0.
