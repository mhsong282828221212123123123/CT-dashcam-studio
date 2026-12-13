import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ct_scene.v13_live.v13_trajectory import stabilize_vehicles


def frames(xs):
    return [dict(time_s=i / 20, actors=[dict(id="car", position_W=[x, 0., 2.],
                 yaw_rad=np.radians(179 if i % 2 else -179))]) for i, x in enumerate(xs)]


class TrajectoryTests(unittest.TestCase):
    def test_spike_wrap_and_height(self):
        states = frames([0, .2, .4, 10, .8, 1, 1.2])
        stats = stabilize_vehicles(states, Path("missing.json"))
        self.assertGreater(stats["before"]["max_speed_mps"], 30)
        self.assertAlmostEqual(stats["after"]["max_speed_mps"], 4)
        self.assertLess(stats["after"]["p95_yaw_delta_deg"], 1)
        self.assertGreater(abs(states[3]["actors"][0]["yaw_rad"]), 3)
        self.assertEqual(states[3]["actors"][0]["position_W"][2], 2)

    def test_camera_change_and_gap(self):
        for side in ("right_repeater", "left_repeater"):
            states = frames([0.] * 8 + [1.] * 8 + [100., 100.])
            states[16]["actors"] = []
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "actors.json"
                samples = [dict(camera_id="front", time_s=.35), dict(camera_id=side, time_s=.4)]
                path.write_text(json.dumps([dict(id="car", samples=samples)]))
                stats = stabilize_vehicles(states, path)
            self.assertLess(stats["after"]["max_jump_m"], .15)
            self.assertEqual(stats["after"]["pairs"], 15)
            self.assertEqual(states[-1]["actors"][0]["position_W"][0], 100.)

    def test_continuous_burst_rejoins_valid_motion(self):
        states = frames([0., 1.6, 3.2, 4.8, 5., 5.2, 5.4, 5.6])
        stats = stabilize_vehicles(states, Path("missing.json"))
        self.assertLess(stats["after"]["max_speed_mps"], 27)
        self.assertGreater(states[-1]["actors"][0]["position_W"][0], 5.)

    def test_short_track_speed_limit(self):
        stats = stabilize_vehicles(frames([0., 4.]), Path("missing.json"))
        self.assertLessEqual(stats["after"]["max_speed_mps"], 30)

    def test_bridges_compatible_gap_without_changing_observed_population(self):
        states = frames([i * .12 for i in range(20)])
        for state in states:
            state["actors"][0].update(model="sedan", rear_appearance={"confidence": .8})
        for i in range(8, 14):
            states[i]["actors"] = [{"id": "other", "position_W": [8., 1., 0.], "yaw_rad": 0.}]
        stats = stabilize_vehicles(states, Path("missing.json"))
        self.assertEqual(stats["before"]["pairs"], stats["after"]["pairs"])
        self.assertEqual(stats["gaps"]["restored"], 6)
        self.assertEqual(stats["gaps"]["missing_after"], 0)
        self.assertAlmostEqual(stats["all_rendered"]["max_speed_mps"], 2.4)
        for i in range(8, 14):
            actors = states[i]["actors"]
            self.assertEqual([a["id"] for a in actors], ["other", "car"])
            self.assertEqual(actors[1]["model"], "sedan")
            self.assertEqual(actors[1]["rear_appearance"], {"confidence": .8})
            self.assertAlmostEqual(actors[1]["position_W"][0], i * .12)
            self.assertEqual(actors[1]["position_W"][2], 2.)
            self.assertGreater(abs(actors[1]["yaw_rad"]), 3.)

    def test_rejects_long_gap_and_incompatible_heading(self):
        for gap, expected in ((range(5, 12), "duration"), (range(8, 10), "heading")):
            states = frames([i * .10 for i in range(18)])
            for i in gap:
                states[i]["actors"] = []
            states[gap.stop]["actors"][0]["yaw_rad"] = 0.
            stats = stabilize_vehicles(states, Path("missing.json"))
            self.assertEqual(stats["gaps"]["rejections"], {expected: 1})
            self.assertEqual(stats["gaps"]["missing_after"], len(gap))
            self.assertTrue(all(not states[i]["actors"] for i in gap))

    def test_repair_initial_burst_does_not_raise_velocity_after_burst(self):
        speeds = np.r_[np.full(10, 32.), 27., 24., 21., 18., 16., 15., 13., 12.,
                       np.full(50, 4.)]
        states = frames(np.r_[0., np.cumsum(speeds * .05)])
        stats = stabilize_vehicles(states, Path("missing.json"))
        self.assertLessEqual(stats["after"]["p95_speed_mps"], stats["before"]["p95_speed_mps"])
        self.assertLess(stats["after"]["max_jump_m"], 1.)
        self.assertAlmostEqual(states[-1]["actors"][0]["position_W"][0], np.sum(speeds * .05))

    def test_numpy_edge_evidence_serializes_in_metrics(self):
        states = frames([0., .2, .4, .6, .8])
        stats = stabilize_vehicles(states, Path("missing.json"), edge_error=lambda a: np.float64(.1))
        self.assertEqual(stats["road_edge"]["compared"], len(states))
        self.assertEqual(json.loads(json.dumps(stats))["road_edge"]["worsened_over_0_1m"], 0)
