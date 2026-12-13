import unittest
import numpy as np
from ct_scene.v13_live.v15_road import (aggregate, enhance_ground, mask_feather,
                                        near_blend, road_metrics,
                                        selective_detail, source_quality)


class NearFusionTests(unittest.TestCase):
    def test_spacing(self):
        self.assertEqual(near_blend([]), 0.)
        self.assertEqual(near_blend([1.]), 0.)
        self.assertEqual(near_blend([0., .5, 1., 9.]), 0.)
        self.assertAlmostEqual(near_blend([0., 2.25, 4.5]), .5)
        self.assertEqual(near_blend([0., 4., 8.]), 1.)

    def test_feather_image_and_mask_edges(self):
        mask = np.ones((100, 120), np.float32)
        mask[:, 60:65] = 0.
        weight = mask_feather(mask)
        self.assertTrue(np.all(weight[:, 60:65] == 0.))
        self.assertTrue(np.all(np.diff(weight[50, :15]) >= 0.))
        self.assertAlmostEqual(weight[50, 0], weight[50, 59])
        self.assertLess(weight[50, 59], .05)
        self.assertEqual(weight[50, 30], 1.)
        self.assertEqual(weight.dtype, np.float32)


class RoadTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((64,64,3),.3,np.float32)
        self.rgb[:,25:35] = .8
        self.mask = np.ones((64,64),bool)

    def test_unobserved_unchanged(self):
        out = selective_detail(self.rgb, self.rgb+.05, ~self.mask, self.mask)
        np.testing.assert_array_equal(out,self.rgb)

    def test_reject_disagreement(self):
        other = np.roll(self.rgb,10,axis=1)
        out = selective_detail(self.rgb, other, self.mask, self.mask)
        np.testing.assert_array_equal(out,self.rgb)

    def test_identity(self):
        r = aggregate([road_metrics(self.rgb,self.rgb,self.mask)])
        self.assertAlmostEqual(r["ssim"],1.,places=4)
        self.assertEqual(r["unmatched_edge_ratio"],0.)

    def test_source(self):
        q = source_quality(self.rgb,self.mask)
        self.assertGreater(q[30,25],q[30,5])

    def test_foreground(self):
        x = (self.rgb*255).astype(np.uint8)
        packet = dict(rgba=np.full((64,64,4),255,np.uint8),support=self.mask*255,
                      ground_depth=self.mask*5)
        np.testing.assert_array_equal(enhance_ground(x,x+10,packet),x)
        packet["rgba"][:]=0
        self.assertTrue(np.any(enhance_ground(x,x+10,packet)!=x))
