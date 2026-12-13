import unittest
import numpy as np

from ct_scene.v13_live.v15_position import speed_limits, reliability, collisions
from ct_scene.v13_live.v13_trajectory import _filter
from ct_scene.v13_live.v13_static_vehicles import _fuse_motion


class PositionTests(unittest.TestCase):
    def test_motorway(self):
        t = np.arange(36)*.05
        poses = np.column_stack((t*37, t*0, t*0))
        result = _filter(t, poses, [], np.arange(len(t)))
        np.testing.assert_allclose(result, poses, atol=1e-7)

    def test_spike(self):
        t = np.arange(20)*.05
        xy = np.zeros((len(t),2))
        xy[8,0] = 7.
        self.assertTrue((speed_limits(t,xy)==30).all())

    def test_contact(self):
        box = np.array([100,150,300,260])
        def weight(b,d):
            return reliability(b, (1280,960), "front", d, 1.)
        self.assertGreater(weight(box,12), weight(box,45))
        self.assertEqual(weight(box+[0,0,0,700],12),0)

    def test_traffic_conflict(self):
        image = dict(stationary_evidence=.8, dynamic_evidence=.1)
        drive = dict(net_fraction=.95, departure_m=0, forward_run_m=5)
        stats = dict(duration_s=2,count=10,net_speed_mps=18,median_speed_mps=18)
        result = _fuse_motion("static","prior",.8,image,{"front":(drive,stats)},.99)
        self.assertEqual(result[:2],("dynamic","uncertain"))

    def test_overlap(self):
        actors = [dict(model="car",id=str(i),position_W=[i,0,0],yaw_rad=0.) for i in range(2)]
        self.assertEqual(collisions([dict(actors=actors)], {"car":[4,2,1.5]})["frames"],1)
