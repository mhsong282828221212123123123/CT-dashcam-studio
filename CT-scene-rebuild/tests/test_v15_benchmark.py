import unittest

from ct_scene.v13_live.v15_benchmark import check_config, summarize


class BenchmarkTests(unittest.TestCase):
    def test_failed_scene_counted(self):
        rows = [dict(id="a", split="holdout", error="failed"),
                dict(id="b", split="holdout", matched=12., delta=-.4)]
        summary = summarize(rows)
        self.assertEqual(summary["all"]["count"], 2)
        self.assertEqual(summary["holdout"]["failed"], ["a"])
        self.assertEqual(summary["all"]["delta"], -.4)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            check_config(dict(gs_steps=400), dict(start=0, end=8))
