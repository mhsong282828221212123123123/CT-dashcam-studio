import unittest

from ct_scene.v13_live.v13_composite_range import bev_hud_text


class BevHudTests(unittest.TestCase):
    def test_resolution_precision(self):
        for value, label in ((.04, "0.04"), (.03, "0.03"), (.025, "0.025"), (.0325, "0.0325")):
            with self.subTest(resolution=value):
                self.assertTrue(bev_hud_text(value).startswith(label + " m/px BEV (3x3 SS)"))
