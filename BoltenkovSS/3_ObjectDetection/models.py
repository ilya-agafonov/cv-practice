import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np

from image_io import Image


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float
    class_name: str = "CAR"


class ModelWrapper(ABC):
    input_size = (640, 640)
    centered = True
    pixel_scale = 1 / 255
    weights_name: str
    weights_url: str
    weights_sha256: str

    def __init__(self, weights: Path, classnames: list[str], confidence: float, nms_iou: float):
        if "car" not in classnames:
            raise ValueError("Class names must include 'car'")
        if not weights.is_file():
            raise FileNotFoundError(f"ONNX weights not found: {weights}")
        self.net = cv2.dnn.readNetFromONNX(str(weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.car_id = classnames.index("car")
        self.class_count = len(classnames)
        self.confidence = confidence
        self.nms_iou = nms_iou

    @classmethod
    def default_weights(cls, directory: Path) -> Path:
        path = directory / cls.weights_name
        if path.exists():
            return path

        directory.mkdir(parents=True, exist_ok=True)
        logging.info("Downloading %s to %s", cls.weights_name, directory)
        with TemporaryDirectory(dir=directory) as temp:
            download = Path(temp) / cls.weights_name
            digest = sha256()
            try:
                with urlopen(cls.weights_url, timeout=30) as response, download.open("wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
                        digest.update(chunk)
            except (OSError, HTTPException) as error:
                raise OSError(f"Cannot download {cls.weights_name}: {error}") from error

            if digest.hexdigest() != cls.weights_sha256:
                raise ValueError(f"SHA-256 mismatch for {cls.weights_name}")
            download.replace(path)
        return path

    def set_input(self, image: np.ndarray) -> None:
        blob, self.padding, self.resize_scale = Image(image).letterbox(
            self.input_size, self.centered, self.pixel_scale,
        )
        self.image_height, self.image_width = image.shape[:2]
        self.net.setInput(blob)

    def inference(self) -> np.ndarray:
        return self.net.forward()

    @abstractmethod
    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (cx, cy, width, height) boxes and per-class scores."""

    def output_rows(self, output: np.ndarray, fields: int) -> np.ndarray:
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != fields:
            raise ValueError(f"Unexpected model output {output.shape}; expected (1, N, {fields})")
        return output[0]

    def process_output(self, output: np.ndarray) -> list[Detection]:
        boxes, class_scores = self.decode(output)
        confidence = class_scores[:, self.car_id]
        is_car = class_scores.argmax(axis=1) == self.car_id
        finite = np.isfinite(boxes).all(axis=1) & np.isfinite(confidence)
        keep = is_car & (confidence >= self.confidence) & finite
        boxes, confidence = boxes[keep], confidence[keep]

        centers = boxes[:, :2]
        half_sizes = boxes[:, 2:] / 2
        corners = np.column_stack((centers - half_sizes, centers + half_sizes))
        left, top = self.padding
        scale_x, scale_y = self.resize_scale
        corners[:, 0::2] = np.clip((corners[:, 0::2] - left) / scale_x, 0, self.image_width)
        corners[:, 1::2] = np.clip((corners[:, 1::2] - top) / scale_y, 0, self.image_height)
        sizes = corners[:, 2:] - corners[:, :2]
        valid = (sizes > 0).all(axis=1)
        corners, confidence = corners[valid], confidence[valid]
        if not len(corners):
            return []

        nms_boxes = np.column_stack((corners[:, :2], sizes[valid]))
        # Confidence has already been checked, including scores equal to the threshold.
        indices = cv2.dnn.NMSBoxes(nms_boxes.tolist(), confidence.tolist(), 0.0, self.nms_iou)
        return [Detection(tuple(corners[i].tolist()), float(confidence[i])) for i in indices]


class YOLOv5(ModelWrapper):
    weights_name = "yolov5n.onnx"
    weights_url = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"
    weights_sha256 = "04f0e55c26f58d17145b36045780fe1250d5bd2187543e11568e5141d05b3262"

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = self.output_rows(output, 5 + self.class_count)
        objectness = rows[:, 4:5]
        return rows[:, :4], objectness * rows[:, 5:]


class YOLOv8(ModelWrapper):
    input_size = (640, 480)
    weights_name = "yolov8n.onnx"
    weights_url = "https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n.onnx"
    weights_sha256 = "fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a"

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if output.ndim != 3:
            raise ValueError(f"Unexpected YOLOv8 output shape: {output.shape}")
        rows = self.output_rows(output.transpose(0, 2, 1), 4 + self.class_count)
        return rows[:, :4], rows[:, 4:]


class YOLOX(ModelWrapper):
    centered = False
    pixel_scale = 1.0
    weights_name = "yolox.onnx"
    weights_url = (
        "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
        "models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
    )
    weights_sha256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"

    def __init__(self, weights: Path, classnames: list[str], confidence: float, nms_iou: float):
        super().__init__(weights, classnames, confidence, nms_iou)
        width, height = self.input_size
        grids = []
        strides = []
        for stride in (8, 16, 32):
            y, x = np.indices((height // stride, width // stride), dtype=np.float32)
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full((x.size, 1), stride, dtype=np.float32))
        self.grid = np.concatenate(grids)
        self.strides = np.concatenate(strides)

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = self.output_rows(output, 5 + self.class_count)
        if len(rows) != len(self.grid):
            raise ValueError(f"Expected {len(self.grid)} YOLOX predictions, got {len(rows)}")
        centers = (rows[:, :2] + self.grid) * self.strides
        sizes = np.exp(rows[:, 2:4]) * self.strides
        objectness = rows[:, 4:5]
        return np.column_stack((centers, sizes)), objectness * rows[:, 5:]


MODELS = {"yolov5": YOLOv5, "yolov8": YOLOv8, "yolox": YOLOX}
