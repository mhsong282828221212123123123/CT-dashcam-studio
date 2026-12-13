import tempfile
import unittest
from pathlib import Path

import numpy as np

from ct_scene.v13_live.v14_cache import object_key, read_model, write_model
from ct_scene.v13_live.v14_object import composite_objects


class ObjectCacheTests(unittest.TestCase):
    def test_cache_key_changes_with_source_masks_and_calibration(self):
        data = dict(masks=np.ones((2, 3)), fixed_intrinsics=np.eye(3), actor_id=np.array("parked-a"))
        opts = dict(steps=600, revision="test", source="source-1", mesh="mesh-1")
        key = object_key(data, **opts)
        self.assertNotEqual(key, object_key(data, **(opts | {"source": "source-2"})))
        self.assertNotEqual(key, object_key(data | {"masks": np.zeros((2, 3))}, **opts))
        self.assertNotEqual(key, object_key(data | {"fixed_intrinsics": np.eye(3)*2}, **opts))
        self.assertEqual(key, object_key(data | {"chase_views": np.eye(4)}, **opts))

    def test_cache_rejects_incomplete_or_wrong_identity(self):
        n = 8000
        model = dict(means=np.zeros((n, 3), np.float32), quats=np.tile([1., 0., 0., 0.], (n, 1)),
                     scales=np.ones((n, 3), np.float32), opacities=np.ones(n, np.float32),
                     colors=np.zeros((n, 3), np.float32))
        report = dict(gaussians=n, accepted=True, source_cameras=["front"], validation_indices=[2],
                      trained={"mask_iou": .91})
        data = dict(center=np.zeros(3), yaw=0., actor_id="parked")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.npz"
            write_model(path, "correct", model, report, data)
            self.assertIsNotNone(read_model(path, "correct"))
            self.assertIsNone(read_model(path, "wrong"))
            path.write_bytes(path.read_bytes()[:64])
            self.assertIsNone(read_model(path, "correct"))

    def test_object_layers_depth_sort_per_pixel_and_respect_glb(self):
        bg = np.zeros((1, 3, 3), dtype=np.uint8)
        glb = np.full_like(bg, 90)
        depth = np.array([[1., 1., .92]])
        red = dict(origin=(0, 0), rgb=np.tile([1., 0., 0.], (1, 3, 1)),
                   alpha=np.ones((1, 3)), depth=np.array([[2., 5., 4.]]))
        blue = dict(origin=(0, 0), rgb=np.tile([0., 0., 1.], (1, 3, 1)),
                    alpha=np.ones((1, 3)), depth=np.array([[5., 2., 4.]]))
        image, counts = composite_objects(bg, glb, depth, {"red": red, "blue": blue})
        np.testing.assert_array_equal(image, [[[255, 0, 0], [0, 0, 255], [90, 90, 90]]])
        self.assertEqual(counts, {"red": True, "blue": True})
        reverse, _ = composite_objects(bg, glb, depth, {"blue": blue, "red": red})
        np.testing.assert_array_equal(image, reverse)
