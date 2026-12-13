import unittest
import numpy as np
from ct_scene.v13_live.v154_detail import build_detail, resolve_luma, tile_projection


class DetailTests(unittest.TestCase):
    def view(self):
        view=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,1.5],[1.,0.,0.,0.],[0.,0.,0.,1.]])
        image=np.full((128,128,3),.45,np.float32)
        image[:,62:66]=.55
        return dict(camera_id="front",is_val=False,viewmat_np=view,
                    K_np=np.array([[80.,0.,64.],[0.,80.,64.],[0.,0.,1.]]),
                    img_exp_f32=image,road_clear_np=np.ones((128,128),bool))

    def test_projection(self):
        view=self.view()
        (y,x),m=tile_projection(view,np.zeros(2),np.eye(2),(-1.,19.,-4.,4.),(401,1001))
        uv=m @ [450-x.start,200-y.start,1.]
        np.testing.assert_allclose(uv/uv[2],[64,79,1])

    def test_fine_detail(self):
        v=self.view()
        base=np.ones((267,667,4),np.float32)
        base[:,:,:3]=.45
        def bake(views):
            return build_detail(views,np.zeros(2),np.eye(2),(-1.,19.,-4.,4.),base,.03)
        atlas,m=bake([v,dict(v,is_val=True)])
        self.assertIsNone(atlas)
        atlas,m=bake([v,v])
        self.assertTrue(m["active"])
        self.assertEqual(atlas.shape,(401,1001))
        self.assertGreater(float(atlas.max()),0.)
        self.assertLessEqual(float(atlas.max()),.101)
        self.assertEqual(np.count_nonzero(atlas[:,:240]),0)

    def test_no_detail_on_conflicts(self):
        a=np.ones((24,24),np.float32)
        corr,_=resolve_luma(a,a*.5,a*.35,a*2,a*.4,a>0)
        np.testing.assert_equal(corr,0.)
