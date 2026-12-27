from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from object_detection.frames import Frame, FrameReader, FrameWriter
from object_detection.metrics import (
    Stats,
    calculate_frame_stats,
    calculate_metrics,
    evaluate_dataset,
    intersection_over_union,
    load_ground_truth,
)
from object_detection.utils import Detection, Image


class DetectionTest(unittest.TestCase):
    def test_one_match_per_car_and_inclusive_threshold(self):
        target = (0, 0, 20, 10)
        half = Detection((0, 0, 10, 10), "CAR", 0.9)
        self.assertEqual(intersection_over_union(half.box, target), 0.5)
        self.assertEqual(calculate_frame_stats([half, half], [target], 0.5), Stats(1, 1, 0))
        self.assertEqual(calculate_frame_stats([half], [target], 0.51), Stats(0, 1, 1))

    def test_confidence_order_and_unmatched_boxes(self):
        truth = [(0, 0, 10, 10), (4, 0, 14, 10)]
        low = Detection((0, 0, 10, 10), "CAR", 0.3)
        high = Detection((1, 0, 11, 10), "CAR", 0.9)
        self.assertEqual(calculate_frame_stats([low, high], truth, 0.5), Stats(1, 1, 1))

    def test_empty_frames_and_global_ratios(self):
        extra = Detection((3, 5, 6, 8), "CAR", 0.9)
        stats = [
            calculate_frame_stats([extra], [], 0.5),
            calculate_frame_stats([], [extra.box], 0.5),
            Stats(2, 0, 1),
        ]
        self.assertEqual(calculate_metrics(evaluate_dataset(stats)), (0.5, 1 / 3))
        self.assertEqual(calculate_metrics(Stats(0, 0, 0)), (0, 0))

    def test_class_filter_and_bad_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boxes.txt"
            path.write_text("0 BUS 10 5 20 25\n1 CAR 0 0 30 40\n", encoding="utf-8")
            self.assertEqual(load_ground_truth(path), {1: [(0, 0, 30, 40)]})
            path.write_text("0 CAR 1 1 0 3", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "boxes.txt:1"):
                load_ground_truth(path)

    def test_non_square_resize_and_padding(self):
        for height, width in ((480, 640), (640, 480)):
            for center in (True, False):
                image = Image(np.zeros((height, width, 3), np.uint8), 416, centered=center, fill=114)
                self.assertEqual(image.blob(rgb=True).shape, (1, 3, 416, 416))
                full = np.array([[0, 0, 416, 416]], np.float32)
                np.testing.assert_allclose(image.restore(full), [[0, 0, width, height]])
                x = image.left + 0.65 * 100
                y = image.top + 0.65 * 200
                box = np.array([[x, y, x + 65, y + 65]], np.float32)
                np.testing.assert_allclose(image.restore(box), [[100, 200, 200, 300]])

    def test_directory_keeps_ids_and_partial_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            frames = [Frame(index, np.zeros((32, 48, 3), np.uint8)) for index in (10, 0, 2)]
            FrameWriter.create(path, 25).write_all([frames])
            reader = FrameReader.create(path)
            ids = [[f.frame_id for f in batch] for batch in reader.batches(2)]
            self.assertEqual(ids, [[0, 2], [10]])


if __name__ == "__main__":
    unittest.main()
