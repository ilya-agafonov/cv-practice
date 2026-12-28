from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from object_detection.models import NanoDet, YoloV5, YoloX


class OutputTest(unittest.TestCase):
    def make_detector(self, wrapper):
        with patch("cv2.dnn.readNetFromONNX"), patch("pathlib.Path.is_file", return_value=True):
            return wrapper(Path("unused.onnx"), ["PERSON", "BIKE", "CAR"], "CAR", 0.2, 0.45)

    def test_yolov5_score_and_coordinates(self):
        model = self.make_detector(YoloV5)
        rows = np.array([[[40, 50, 20, 40, 0.75, 0, 0, 0.8],
                          [40, 50, 20, 40, 0.20, 0, 0, 0.6]]], dtype=np.float32)
        boxes, scores = model.process_output([rows])
        np.testing.assert_allclose(scores, [0.6])
        np.testing.assert_allclose(boxes, [[30, 30, 50, 70]])

    def test_yolox_resets_grid_at_each_scale(self):
        model = self.make_detector(YoloX)
        rows = np.zeros((1, 3549, 8), np.float32)
        rows[0, [0, 52**2, 52**2 + 26**2]] = [0.5, 0.5, 0, 0, 1, 0, 0, 1]
        boxes, _ = model.process_output([rows])
        np.testing.assert_allclose(boxes, [[0, 0, 8, 8], [0, 0, 16, 16], [0, 0, 32, 32]])

    def test_nanodet_pairs_heads_by_shape(self):
        model = self.make_detector(NanoDet)
        scores = [np.zeros((1, side**2, 3), np.float32) for side in (52, 26, 13)]
        distances = [np.zeros((1, side**2, 32), np.float32) for side in (52, 26, 13)]
        scores[0][0, 53, 2] = 0.7
        boxes, confidence = model.process_output(scores + distances[::-1])
        np.testing.assert_allclose(confidence, [0.7])
        # Uniform logits give mean distance 3.5 * 8 around center (11.5, 11.5).
        np.testing.assert_allclose(boxes, [[-16.5, -16.5, 39.5, 39.5]])
