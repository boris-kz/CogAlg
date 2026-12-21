"""Run from frame_2D_alg with python -m unittest test_edge_gradient."""
import unittest

import numpy as np

from frame_blobs import comp_pixel, frame_blobs_root
from slice_edge import select_max, slice_edge, slice_edge_root


class TestEdgeGradient(unittest.TestCase):
    # g = [105, 255, 150], increasing x points from light to dark.
    step = np.tile([255., 255., 150., 0., 0.], (3, 1))

    def test_frame_and_blob_sums(self):
        frame = frame_blobs_root(comp_pixel(self.step))
        edge, = frame.N_
        self.assertEqual(edge.G, 510)
        np.testing.assert_array_equal(frame.kern, [660, 510, 0, -510])

    def test_maximum_and_slice_rotate_with_step(self):
        for image, peak, axis in ((self.step, (0, 1), (0, -1)),
                                  (self.step.T, (1, 0), (-1, 0))):
            with self.subTest(axis=axis):
                frame = frame_blobs_root(comp_pixel(image))
                edge, = frame.N_
                self.assertEqual(select_max(edge), {peak: axis})
                slice_edge_root(frame)
                P, = edge.P_
                self.assertEqual(P.axis, axis)
                self.assertEqual(set(P.yx_), set(edge.dert_))

    def test_strongest_peak_seeds_slice(self):
        # Both ends are maxima. The larger g has the more negative dx.
        dert__ = np.array([[200, 200, 200], [160, 140, 205], [0, 0, 45],
                          [-160, -140, -200], [0, 0, 0]], dtype=float)
        edge, = frame_blobs_root(dert__[:, None, :]).N_
        P_ = slice_edge(edge).P_
        self.assertEqual(len(P_), 1)
        np.testing.assert_allclose(P_[0].axis, (45 / 205, -200 / 205))
