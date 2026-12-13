import unittest
import numpy as np
from ct_scene.v13_live.v153_geometry import fit_plane, invert_strip, sample_extent


class GeometryTests(unittest.TestCase):
    def test_bent_strip(self):
        angle=np.arange(35)/12
        xy=np.stack((12*np.sin(angle),12*(1-np.cos(angle))),axis=1)
        normals=np.stack((-np.sin(angle),np.cos(angle)),axis=1)
        k=np.arange(1,30)
        n=.7*normals[k]+.3*normals[k+1]
        points=.7*xy[k]+.3*xy[k+1]+4*n/np.linalg.norm(n,axis=1)[:,None]
        s,d,valid=invert_strip(points,k+.43+5,xy,normals,5)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(s,k+.3+5,atol=1e-6)
        np.testing.assert_allclose(d,4,atol=1e-6)

    def test_no_extension(self):
        xy=np.array([[0.,0.],[1.,0.]])
        _,_,valid=invert_strip(np.array([[4.,2.]]),np.array([1.]),xy,np.array([[0.,1.],[0.,1.]]),0.)
        self.assertFalse(valid[0])

    def test_masked_flat(self):
        gray=np.ones((200,200),np.float32)
        points=np.ones((500,3))*10
        k=np.diag([100.,100.,1.])
        for mask in [gray,gray*0]:
            np.testing.assert_equal(fit_plane(gray,mask,points,k,np.ones(500)),0.)

    def test_grid_endpoint(self):
        self.assertAlmostEqual(sample_extent(-1,.03,101),2.)
        with self.assertRaises(ValueError):
            sample_extent(0,.03,1)
