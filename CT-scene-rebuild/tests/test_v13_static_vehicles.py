import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ct_scene.v13_live.v13_static_vehicles import (
    _fuse_motion,
    _long_track_static,
    classify_vehicle_tracks,
    strip_heavy_fields,
)


def _write_scene_inputs(
    root: Path,
    track_points: dict[str, list[tuple[float, float, float]]],
    actors_meta: list[dict] | None = None,
) -> Path:
    by_t: dict[float, list[dict]] = {}
    for aid, pts in track_points.items():
        for t, x, y in pts:
            by_t.setdefault(round(float(t), 4), []).append({
                "id": aid,
                "model": "sedan",
                "position_W": [float(x), float(y), 0.0],
                "yaw_rad": 0.0,
            })
    states_path = root / "render-states.jsonl"
    with states_path.open("w", encoding="utf-8") as f:
        for t in sorted(by_t.keys()):
            f.write(json.dumps({"time_s": t, "actors": by_t[t]}) + "\n")
    if actors_meta is not None:
        (root / "actors.json").write_text(json.dumps(actors_meta), encoding="utf-8")
    return states_path


class V13StaticVehicleTests(unittest.TestCase):
    def test_parked_photo_evidence_can_override_world_depth_drift(self):
        image = dict(stationary_evidence=.94, dynamic_evidence=.03)
        decision = _fuse_motion("dynamic", "sustained_world_motion", .9, image, {}, .91)
        self.assertEqual(decision[:3], ("static", "static", "stationary_image_overrides_world_drift"))

    def test_integrated_departure_needs_direct_support_with_partial_optical_coverage(self):
        image = dict(stationary_evidence=.39, dynamic_evidence=0., uncovered_span_s=2.8,
                     uncertainty_reason="partial", by_camera={"right_repeater": {"stationary_support": .8}})
        observed = dict(net_fraction=.62, forward_run_m=0., departure_m=0.)
        metrics = dict(count=25, duration_s=8., net_speed_mps=.75, median_speed_mps=1.2)
        cameras = {"right_repeater": (observed, metrics)}
        parked = _fuse_motion("dynamic", "stop_then_departure", .9, image, cameras, .4)
        self.assertEqual(parked[:2], ("static", "static"))
        uncertain = _fuse_motion("dynamic", "stop_then_departure", .9, dict(image, uncovered_span_s=4.),
                                 cameras, .4)
        self.assertEqual(uncertain[:2], ("dynamic", "uncertain"))
        departed = _fuse_motion("dynamic", "stop_then_departure", .9, image,
                                {"right_repeater": (dict(observed, departure_m=4.), metrics)}, .4)
        self.assertEqual(departed[:2], ("dynamic", "uncertain"))

    def test_missing_images_keep_dynamic_export_and_report_uncertainty(self):
        image = dict(stationary_evidence=0., dynamic_evidence=0., uncovered_span_s=4.,
                     by_camera={}, uncertainty_reason="no_reliable_same_camera_image_pairs")
        status = _fuse_motion("dynamic", "motion_thresholds", .7, image, {}, None)
        self.assertEqual(status[:2], ("dynamic", "uncertain"))
        self.assertEqual(status[-1], "no_reliable_same_camera_image_pairs")

    def test_moving_and_departing_keep_the_dynamic_render_path(self):
        image = dict(stationary_evidence=.88, dynamic_evidence=.84, departure_s=3.,
                     by_camera={"front": {"start_s": .1}}, confirmed_stop_spans=[[.2, 3.]])
        self.assertEqual(_fuse_motion("static", "world_cluster", .8, image, {}, .9)[:2],
                         ("dynamic", "parked_then_departed"))
        image["confirmed_stop_spans"] = [[1.5, 3.]]
        self.assertEqual(_fuse_motion("static", "world_cluster", .8, image, {}, .9)[:2],
                         ("dynamic", "temporarily_stopped"))
        image["departure_s"] = None
        self.assertEqual(_fuse_motion("static", "world_cluster", .8, image, {}, .9)[:2],
                         ("dynamic", "dynamic"))

    def test_long_track_limits(self):
        window = dict(count=30, duration_s=5., net_speed_mps=.8, median_speed_mps=2.3)
        full = dict(window, net_speed_mps=.85)
        self.assertEqual(_long_track_static(window, full), "window")
        for key, value in (("duration_s", 4.99), ("count", 29), ("net_speed_mps", .801),
                           ("median_speed_mps", 2.301)):
            under = dict(window, **{key: value})
            self.assertIsNone(_long_track_static(under, under))
        self.assertIsNone(_long_track_static(window, dict(full, net_speed_mps=.851)))

    def test_long_track_precedes_distance_guard_and_handles_trim(self):
        # A single endpoint depth error crosses the old distance guard.
        drift = [(i * .2, 3.8 if i else 0., 0.) for i in range(41)]
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_scene_inputs(Path(tmp), {"front-a": drift})
            entire = classify_vehicle_tracks(path)
            trimmed = classify_vehicle_tracks(path, window_end_s=1.)
        for result, source in ((entire, "window"), (trimmed, "full")):
            self.assertEqual(result["static_ids"], ["front-a"])
            self.assertEqual(result["tracks"]["front-a"]["long_track_static_source"], source)
            self.assertEqual(strip_heavy_fields(result)["thresholds"]["long_track_static"]["min_count"], 30)

    def test_depth_spike_parked_vehicle_is_static(self):
        # 10s track with end_to_end_m=1.36m, median_speed_mps~=0.40 m/s, and a 1-frame spike (>=138 m/s)
        pts = []
        n = 51
        for i in range(n):
            t = i * 0.2
            x = (1.36 * i / (n - 1)) + (0.04 if i % 2 == 0 else -0.04)
            y = 2.0
            if i == 25:
                x += 28.0  # 1-frame depth outlier spike (~140 m/s)
            pts.append((t, x, y))

        with tempfile.TemporaryDirectory() as tmp:
            states = _write_scene_inputs(Path(tmp), {"front-0001": pts})
            res = classify_vehicle_tracks(states)

        self.assertEqual(res["static_ids"], ["front-0001"])
        self.assertEqual(res["dynamic_ids"], [])
        m = res["tracks"]["front-0001"]["full"]
        self.assertAlmostEqual(m["end_to_end_m"], 1.36, places=2)
        self.assertGreater(m["max_speed_mps"], 130.0)
        self.assertLess(m["median_speed_mps"], 0.6)
        self.assertLess(m["net_speed_mps"], 0.2)
        self.assertLess(m["p90_disp_m"], 1.0)

    def test_side_repeater_drift_parked_is_static_while_front_same_drift_is_dynamic(self):
        # 1.8s track with end_to_end_m=1.6m (net_speed_mps ~= 0.89 m/s, median_speed_mps ~= 0.9 m/s):
        # static for side-repeater-only, dynamic for front camera.
        pts = [(i * 0.2, 1.6 * i / 9.0, 3.0) for i in range(10)]
        actors_meta = [
            {
                "id": "left_repeater-0001",
                "local_ids": ["left_repeater-0001"],
                "samples": [{"camera_id": "left_repeater"}, {"camera_id": "reconstructed"}],
            },
            {
                "id": "front-0002",
                "local_ids": ["front-0002"],
                "samples": [{"camera_id": "front"}],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            states = _write_scene_inputs(
                Path(tmp),
                {"left_repeater-0001": pts, "front-0002": pts},
                actors_meta=actors_meta,
            )
            res = classify_vehicle_tracks(states)

        self.assertEqual(res["static_ids"], ["left_repeater-0001"])
        self.assertEqual(res["dynamic_ids"], ["front-0002"])
        self.assertTrue(res["tracks"]["left_repeater-0001"]["side_repeater_only"])
        self.assertFalse(res["tracks"]["front-0002"]["side_repeater_only"])

    def test_multicam_track_uses_general_thresholds(self):
        # Observed by both front and left_repeater -> not side_repeater_only -> general rules apply.
        pts = [(i * 0.2, 1.6 * i / 9.0, 1.0) for i in range(10)]
        actors_meta = [{
            "id": "left_repeater-0010",
            "local_ids": ["left_repeater-0010", "front-0010"],
            "samples": [{"camera_id": "front"}, {"camera_id": "left_repeater"}],
        }]

        with tempfile.TemporaryDirectory() as tmp:
            states = _write_scene_inputs(Path(tmp), {"left_repeater-0010": pts}, actors_meta=actors_meta)
            res = classify_vehicle_tracks(states)

        self.assertEqual(res["dynamic_ids"], ["left_repeater-0010"])
        self.assertFalse(res["tracks"]["left_repeater-0010"]["side_repeater_only"])

    def test_moving_vehicles_and_hard_safety_guards_remain_dynamic(self):
        # True moving vehicle: end_to_end_m=15m, median_speed_mps=5.0 m/s -> dynamic
        moving = [(i * 0.2, 1.0 * i, 0.0) for i in range(16)]
        # Hard guard: end_to_end_m=3.8m (> 3.5m) on side repeater over 10s -> dynamic
        drift_over_guard = [(i * 0.5, 3.8 * i / 20.0, 0.0) for i in range(21)]
        # Hard guard: median_speed_mps=2.2 m/s (> 2.0) even with small end-to-end disp -> dynamic
        oscillating_fast = [(i * 0.2, (0.44 if i % 2 == 0 else 0.0), 0.0) for i in range(12)]

        with tempfile.TemporaryDirectory() as tmp:
            states = _write_scene_inputs(
                Path(tmp),
                {
                    "front-0010": moving,
                    "right_repeater-0002": drift_over_guard,
                    "right_repeater-0003": oscillating_fast,
                },
            )
            res = classify_vehicle_tracks(states)

        self.assertEqual(res["static_ids"], [])
        self.assertEqual(
            sorted(res["dynamic_ids"]),
            ["front-0010", "right_repeater-0002", "right_repeater-0003"],
        )

    def test_parked_in_window_then_drives_away_is_dynamic_and_metadata_kept(self):
        # Parked in [0..4s], then accelerates to 12m in [4.2..8s]
        pts = [(i * 0.2, 0.0, 0.0) for i in range(21)]
        pts.extend((4.2 + j * 0.2, 0.6 * (j + 1), 0.0) for j in range(20))

        with tempfile.TemporaryDirectory() as tmp:
            states = _write_scene_inputs(Path(tmp), {"front-0099": pts})
            res = classify_vehicle_tracks(states, window_start_s=0.0, window_end_s=4.0)

        self.assertEqual(res["dynamic_ids"], ["front-0099"])
        stripped = strip_heavy_fields(res)
        self.assertIn("general", stripped["thresholds"])
        self.assertIn("side_repeater_only", stripped["thresholds"])
        self.assertIn("hard_dynamic_guard", stripped["thresholds"])
        for metric_key in ("net_speed_mps", "median_speed_mps", "p90_disp_m"):
            self.assertIn(metric_key, stripped["tracks"]["front-0099"]["window"])
            self.assertIn(metric_key, stripped["tracks"]["front-0099"]["full"])


    def test_sustained_slow_motion_vetoes_long_track_static(self):
        drive = [(i * .2, i * .14, 0.) for i in range(32)]
        drive += [(i * .2, 31 * .14, 0.) for i in range(32, 44)]
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_scene_inputs(Path(tmp), {"actor": drive})
            res = classify_vehicle_tracks(path)
        row = res["tracks"]["actor"]
        self.assertEqual(row["long_track_static_source"], "window")
        self.assertEqual(row["status"], "dynamic")
        self.assertEqual(row["reason"], "sustained_world_motion")

    def test_background_needs_separated_consistent_views(self):
        from ct_scene.v13_live.v13_static_vehicles import _restoration_evidence
        points = [(i * .2, [0., 0., 0.], 0., "sedan") for i in range(8)]
        samples = [dict(time_s=t, position_W=[0., 0., 0.], camera_id="front",
                        frame_id=str(i), bbox_xyxy=[20, 20, 80, 75], image_height=120)
                   for i, (t, *_) in enumerate(points)]
        times = [t for t, *_ in points]
        for centers, mode in (([[-10., 0.]] * 8, "glb"),
                              ([[-10., 1.5 * (i - 4)] for i in range(8)], "background")):
            pose, yaw, report = _restoration_evidence(points, samples, times, centers, .8)
            self.assertEqual(report["mode"], mode)
            self.assertEqual(pose, [0., 0., 0.])
            self.assertEqual(yaw, 0.)

    def test_glb_fallback_bbox_masks_missing_detection(self):
        from ct_scene.v13_live.v13_side_cleanup import write_mask
        box = [40, 40, 60, 60]
        empty, _ = write_mask([], (100, 100))
        covered, count = write_mask([], (100, 100), static_bboxes=[box], fallback_bboxes=[box])
        self.assertFalse(empty.any())
        self.assertEqual(count, 1)
        self.assertTrue(covered[50, 50])
        self.assertFalse(covered[0, 0])


if __name__ == "__main__":
    unittest.main()
