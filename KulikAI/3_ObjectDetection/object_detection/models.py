from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from .utils import Detection, Image
from .weights import get_weights


class ModelWrapper(ABC):
    """Single-class detector with shared coordinate recovery and NMS."""

    def __init__(self, weights: Path, names: list[str], target: str, confidence: float, nms: float):
        if not weights.is_file():
            raise FileNotFoundError(f"Missing ONNX file: {weights}")
        if target not in names:
            raise ValueError(f"Class {target} is missing from the names file")
        self.target = target
        self.class_id = names.index(target)
        self.class_count = len(names)
        self.confidence = confidence
        self.nms = nms
        self.net = cv2.dnn.readNetFromONNX(str(weights))
        self.output_names = self.net.getUnconnectedOutLayersNames()

    @staticmethod
    def create(model: str, weights: Path | None, names: list[str], target: str,
               confidence: float, nms: float) -> ModelWrapper:
        wrappers = {"yolov5n": YoloV5, "yolox_tiny": YoloX, "nanodet": NanoDet}
        return wrappers[model](weights or get_weights(model), names, target, confidence, nms)

    @abstractmethod
    def set_input(self, frame: np.ndarray) -> Image:
        """Set the model-specific input blob and return its geometry."""

    def inference(self):
        return self.net.forward(self.output_names)

    @abstractmethod
    def process_output(self, outputs) -> tuple[np.ndarray, np.ndarray]:
        """Return corner coordinates in input pixels and target class scores."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        image = self.set_input(frame)
        boxes, scores = self.process_output(self.inference())
        if not len(boxes):
            return []
        boxes = image.restore(boxes)
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        valid = (xywh[:, 2:] > 0).all(axis=1)
        boxes, scores = boxes[valid], scores[valid]
        if not len(boxes):
            return []
        indices = cv2.dnn.NMSBoxes(xywh[valid].tolist(), scores.tolist(), 0.0, self.nms)
        return [
            Detection(tuple(map(float, boxes[i])), self.target, float(scores[i]))
            for i in np.asarray(indices).flatten()
        ]


class YoloBase(ModelWrapper):
    """Both YOLO exports use objectness and class probabilities."""

    @abstractmethod
    def decode(self, rows: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Return centers, widths and heights in input pixels."""

    def process_output(self, outputs) -> tuple[np.ndarray, np.ndarray]:
        if len(outputs) != 1 or outputs[0].ndim != 3 or outputs[0].shape[2] != 5 + self.class_count:
            raise ValueError("Expected YOLO output [1, N, 5 + classes]. Check --weights and --classes.")
        rows = outputs[0][0]
        scores = rows[:, 4].astype(np.float32) * rows[:, 5 + self.class_id].astype(np.float32)
        indices = np.flatnonzero(scores >= self.confidence)
        centers = self.decode(rows, indices)
        half = centers[:, 2:] / 2
        return np.hstack((centers[:, :2] - half, centers[:, :2] + half)), scores[indices]


class YoloV5(YoloBase):
    """YOLOv5n export with centers and sizes already in input pixels."""

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, 640, centered=True, fill=114)
        self.net.setInput(image.blob(rgb=True, scale=1 / 255))
        return image

    def decode(self, rows: np.ndarray, indices: np.ndarray) -> np.ndarray:
        return rows[indices, :4].astype(np.float32)


class YoloX(YoloBase):
    """YOLOX-Tiny export with raw offsets at strides 8, 16 and 32."""

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, 416, centered=False, fill=114)
        self.net.setInput(image.blob(rgb=False))
        return image

    def decode(self, rows: np.ndarray, indices: np.ndarray) -> np.ndarray:
        if len(rows) != 52**2 + 26**2 + 13**2:
            raise ValueError("Expected a 416x416 YOLOX-Tiny export")
        centers = rows[indices, :4].astype(np.float32)
        start = 0
        for stride in (8, 16, 32):
            side = 416 // stride
            end = start + side**2
            mask = (indices >= start) & (indices < end)
            positions = indices[mask] - start
            grid = np.column_stack((positions % side, positions // side))
            centers[mask, :2] = (centers[mask, :2] + grid) * stride
            centers[mask, 2:] = np.exp(centers[mask, 2:]) * stride
            start = end
        return centers


class NanoDet(ModelWrapper):
    """NanoDet-Plus heads predict a distribution for each side of a box."""

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, 416, centered=True, fill=0)
        self.net.setInput(image.blob(
            rgb=True, mean=(103.53, 116.28, 123.675), std=(57.375, 57.12, 58.395),
        ))
        return image

    def process_output(self, outputs) -> tuple[np.ndarray, np.ndarray]:
        # OpenCV versions may return classification and distance tensors in different orders.
        heads = {tensor.shape[1:]: tensor[0] for tensor in outputs}
        boxes, scores = [], []
        for stride in (8, 16, 32):
            side = 416 // stride
            count = side**2
            if (count, self.class_count) not in heads or (count, 32) not in heads or self.class_count == 32:
                raise ValueError("Expected NanoDet 416x416 score and distance heads. Check --weights and --classes.")
            confidence = heads[count, self.class_count][:, self.class_id]
            indices = np.flatnonzero(confidence >= self.confidence)
            logits = heads[count, 32][indices].reshape(-1, 4, 8)
            probabilities = np.exp(logits - logits.max(axis=2, keepdims=True))
            probabilities /= probabilities.sum(axis=2, keepdims=True)
            distances = (probabilities @ np.arange(8, dtype=np.float32)) * stride
            centers = np.column_stack((indices % side, indices // side)) * stride + (stride - 1) / 2
            boxes.append(np.hstack((centers - distances[:, :2], centers + distances[:, 2:])))
            scores.append(confidence[indices])
        return np.vstack(boxes), np.concatenate(scores)
