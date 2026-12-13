import tempfile
import unittest
from pathlib import Path
import numpy as np

from ct_scene.v13_live.v155_contact import clipped_tail, correct_contacts, tire_support, speed_evidence
from ct_scene.v13_live.v15_position import collisions


class ContactTests(unittest.TestCase):
    def test_clipped_depth(self):
        t=np.arange(0,4.,.05)
        xy=np.column_stack((t*3+np.maximum(0.,t-2.)**2*7.,0.*t))
        seen=[dict(time_s=x,image_width=800,camera_id="front",support="detector_observation",
                   bbox_xyxy=[300+x*100,200,800 if x>=1. else 745,560]) for x in t[::4]]
        corrected=clipped_tail(t,xy,seen)
        self.assertLess(corrected[-1,0],18.)
        self.assertIsNone(clipped_tail(t,xy,[dict(s,image_width=1200) for s in seen]))
        self.assertIsNone(clipped_tail(t,np.column_stack((t*36,t*0)),seen))

    def test_preserve_parked(self):
        dims={"sedan":[4.,2.,1.5]}
        a=dict(id="a",model="sedan",position_W=[0.,0.,0.],yaw_rad=0.,v13_parked_fallback=True)
        b=dict(id="b",model="sedan",position_W=[0.,1.78,0.],yaw_rad=0.)
        states=[dict(time_s=0.,actors=[a,b])]
        correct_contacts(states,dims,Path("missing-actors"),{},None)
        self.assertEqual(a["position_W"],[0.,0.,0.])
        self.assertLess(collisions(states,dims)["max_m"],.01)

    def test_road_guard(self):
        a=dict(id="a",model="car",position_W=[0.,0.,0.],yaw_rad=0.)
        b=dict(a,id="b",position_W=[0.,1.8,0.])
        correct_contacts([dict(time_s=0.,actors=[a,b])],{"car":[4.,2.,1.]},
                         Path("missing-actors"),{"a":{}},lambda o:max(0.,o["position_W"][1]-1.8))
        self.assertEqual(b["position_W"][1],1.8)

    def test_tires(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"support.npz"
            np.savez(path,support=np.full((11,11),255),center=np.zeros(2),
                     rotation=np.eye(2),bounds=[-5,5,-5,5],origin=[20.,0.,0.])
            actor=dict(id="car",model="sedan",position_W=[20,0,0],yaw_rad=0.)
            result=tire_support([dict(actors=[actor])],{"sedan":[4,2,1]},path)
            self.assertEqual(result["supported"],4)
            self.assertEqual(result["sites"],4)

    def test_speed_uncertain(self):
        t=np.arange(10.)*.05
        self.assertEqual(speed_evidence(t,np.column_stack((t*35,t*0)),[]),{"pairs":0})
