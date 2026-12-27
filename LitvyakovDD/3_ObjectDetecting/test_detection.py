import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from frames import Frame, FrameReader, FrameWriter
from main import evaluate_dataset
from metrics import calculate_frame_stats, calculate_metrics, iou, load_ground_truth
from models import Image, YOLO, read_classnames


ROOT = Path(__file__).resolve().parent


class TestLetterbox(unittest.TestCase):
    def test_wide_and_rgb_normalization(self):
        frame = np.full((720, 1280, 3), (10, 20, 30), np.uint8)
        image = Image(frame)
        self.assertEqual((image.resized_width, image.resized_height, image.left, image.top), (640, 360, 0, 60))
        blob = image.blob()
        self.assertEqual(blob.shape, (1, 3, 480, 640))
        np.testing.assert_allclose(blob[0, :, 60, 0], np.array([30, 20, 10]) / 255)
        np.testing.assert_allclose(blob[:, :, :60], 114 / 255)
        np.testing.assert_allclose(blob[:, :, 420:], 114 / 255)
        self.assertEqual(image.original_box((100, 110, 150, 100)), (200, 100, 500, 300))

    def test_portrait_with_odd_padding(self):
        image = Image(np.zeros((480, 307, 3), np.uint8))
        padded = image.letterbox()
        self.assertEqual((image.left, image.top), (166, 0))
        self.assertTrue((padded[:, :166] == 114).all())
        self.assertTrue((padded[:, 166:473] == 0).all())
        self.assertTrue((padded[:, 473:] == 114).all())
        self.assertEqual(image.original_box((156, 0, 40, 500)), (0, 0, 30, 480))
        self.assertIsNone(image.original_box((10, 50, 20, 20)))

    def test_native_size_preserves_pixels(self):
        frame = np.random.default_rng(42).integers(256, size=(480, 640, 3), dtype=np.uint8)
        np.testing.assert_array_equal(Image(frame).letterbox(), frame)

    def test_rounding_and_enlargement(self):
        image = Image(np.zeros((333, 517, 3), np.uint8))
        self.assertEqual((image.resized_width, image.resized_height, image.top), (640, 412, 34))
        box = image.original_box((160, 137, 320, 206))
        np.testing.assert_allclose(box, (129.25, 83.25, 387.75, 249.75))


class TestYOLO(unittest.TestCase):
    def setUp(self):
        # Подменяем только загрузку весов. Фильтрация и NMS выполняются реально.
        with patch("cv2.dnn.readNetFromONNX"):
            self.model = YOLO("test.onnx", ROOT / "coco.names", 0.25)
        self.output = np.zeros((1, 84, 6300), dtype=np.float32)
        self.image = Image(np.zeros((480, 640, 3), np.uint8))

    def test_detect_uses_padded_input_and_returns_original_coordinates(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.output[0, :4, 0] = [175, 160, 150, 100]
        self.output[0, 6, 0] = 0.875
        self.model.net.forward.return_value = self.output
        cars = self.model.detect(frame)
        blob = self.model.net.setInput.call_args.args[0]
        np.testing.assert_allclose(blob[0, :, :60], 114 / 255)
        np.testing.assert_allclose(blob[0, :, 60:420], 0)
        np.testing.assert_allclose(blob[0, :, 420:], 114 / 255)
        self.assertEqual(cars, [(0.875, (200, 100, 500, 300))])

    def test_filter_and_nms(self):
        self.output[0, :4, :4] = [[100, 101, 200, 300], [50] * 4, [40] * 4, [20] * 4]
        self.output[0, 6, :4] = [0.9, 0.8, 0.25, 0.6]
        self.output[0, 9, 3] = 0.95  # у последней рамки побеждает автобус
        cars = self.model.process_output(self.output, self.image)
        self.assertEqual(len(cars), 1)
        self.assertAlmostEqual(cars[0][0], 0.9)
        self.assertEqual(cars[0][1], (80, 40, 120, 60))

    def test_nms_before_clipping(self):
        # IoU до обрезки = 0.4, после обрезки было бы 1.
        self.output[0, :4, :2] = [[-1, 2], [4, 4], [10, 4], [4, 4]]
        self.output[0, 6, :2] = [0.9, 0.8]
        self.assertEqual(len(self.model.process_output(self.output, self.image)), 2)

    def test_fractional_boxes_and_padding(self):
        wide = Image(np.zeros((720, 1280, 3), np.uint8))
        self.output[0, :4, :2] = [[100, 100.25], [20, 90], [50, 50], [10, 80]]
        self.output[0, 6, :2] = [0.875, 0.75]
        cars = self.model.process_output(self.output, wide)
        self.assertEqual(cars, [(0.75, (150.5, 0, 250.5, 140))])

    def test_empty_and_incompatible_predictions(self):
        self.assertEqual(self.model.process_output(self.output, self.image), [])
        with self.assertRaises(ValueError):
            self.model.process_output(self.output[0], self.image)
        self.output[0, 6, 0] = np.nan
        with self.assertRaises(ValueError):
            self.model.process_output(self.output, self.image)


class TestFrames(unittest.TestCase):
    def test_video_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sequence.avi"
            writer = FrameWriter.create(path, fps=12)
            try:
                for n in range(9):
                    image = np.full((48, 64, 3), n * 20, np.uint8)
                    writer.write(Frame(n, f"{n}.jpg", image))
            finally:
                writer.release()
            reader = FrameReader.create(path)
            try:
                batches = list(reader.batches())
                self.assertAlmostEqual(reader.fps, 12)
                self.assertEqual(list(map(len, batches)), [8, 1])
                self.assertEqual(batches[-1][0].number, 8)
                self.assertEqual(batches[-1][0].image.shape, (48, 64, 3))
                self.assertAlmostEqual(batches[-1][0].image.mean(), 160, delta=3)
            finally:
                reader.release()

    def test_directory_order_limit_and_batches(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "кадры"
            folder.mkdir()
            for n in (10, 1, 3, 2):
                cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))[1].tofile(folder / f"{n}.png")
            reader = FrameReader.create(folder, validate=True)
            batches = list(reader.batches(limit=3, size=2))
            self.assertEqual([[f.number for f in batch] for batch in batches], [[1, 2], [3]])
            target = Path(tmp) / "результат"
            FrameWriter.create(target).write_all(batches)
            self.assertEqual({p.name for p in target.iterdir()}, {"1.png", "2.png", "3.png"})
            (folder / "01.jpg").touch()
            with self.assertRaises(ValueError):
                FrameReader.create(folder, validate=True)

    def test_input_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.txt"
            path.write_text("0 CAR 1 2 3 4\n0 BUS 10 5 15 7\n", encoding="utf-8-sig")
            self.assertEqual(load_ground_truth(path), {0: [(1, 2, 3, 4)]})
            with self.assertRaises(ValueError):
                read_classnames(path)
            path.write_text("0 CAR 20 2 10 4\n")
            with self.assertRaises(ValueError):
                load_ground_truth(path)


class TestDetection(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 5, 10)), 0.5)

    def test_duplicate(self):
        car = (0, 0, 10, 10)
        detections = [(0.9, car), (0.8, car)]
        self.assertEqual(calculate_frame_stats(detections, [car]), (1, 1, 0))

    def test_empty_frame(self):
        self.assertEqual(calculate_frame_stats([], [(0, 0, 10, 10)]), (0, 0, 1))
        self.assertEqual(calculate_frame_stats([(0.9, (0, 0, 5, 5))], []), (0, 1, 0))
        self.assertEqual(calculate_metrics(0, 0, 0), (0, 0))

    def test_metrics(self):
        self.assertEqual(calculate_metrics(4, 1, 4), (0.5, 0.2))

    def test_dataset_uses_frame_numbers_and_sums_counts(self):
        image = np.zeros((40, 60, 3), np.uint8)
        a, b = (0, 0, 10, 10), (15, 15, 25, 25)
        truth = {7: [a, b], 12: [b]}
        predictions = [(7, image.shape[:2], [(0.9, a)]),
                       (9, image.shape[:2], [(0.7, a), (0.6, b)])]
        with patch("builtins.print"):
            self.assertEqual(evaluate_dataset(predictions, truth), (1, 2, 1))
        with self.assertRaises(ValueError):
            evaluate_dataset(predictions, {7: [(0, 0, 70, 50)]})

    def test_matching_threshold_and_order(self):
        actual = (0, 0, 10, 10)
        self.assertEqual(calculate_frame_stats([(0.9, (0, 0, 5, 10))], [actual]), (1, 0, 0))
        self.assertEqual(calculate_frame_stats([(0.9, (0, 0, 4.99, 10))], [actual]), (0, 1, 1))
        second = (4, 0, 14, 10)
        predictions = [(0.6, (1, 0, 11, 10)), (0.9, actual)]
        self.assertEqual(calculate_frame_stats(predictions, [actual, second]), (2, 0, 0))
