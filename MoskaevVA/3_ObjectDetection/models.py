"""Детекторы COCO с единым интерфейсом для OpenCV DNN."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from image_utils import Image, InputSpec, read_classnames


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    label: str = "CAR"


class ModelWrapper(ABC):
    spec: InputSpec

    def __init__(self, weights: Path, classes: Path, confidence: float, nms: float):
        self.car = read_classnames(classes).index("car")
        self.confidence = confidence
        self.nms = nms
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        self.outputs = self.net.getUnconnectedOutLayersNames()

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, self.spec)
        self.net.setInput(image.blob)
        return image

    def inference(self) -> tuple:
        """Возвращает все выходы, в том числе отдельные головы NanoDet."""
        return tuple(self.net.forward(self.outputs))

    @abstractmethod
    def decode(self, outputs: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Результат — углы x1,y1,x2,y2 в масштабе сети и оценки класса CAR."""

    def process_output(self, outputs: tuple, image: Image) -> list[Detection]:
        boxes, scores = self.decode(outputs)
        boxes = image.restore(boxes)
        size = boxes[:, 2:] - boxes[:, :2]
        valid = (size > 0).all(axis=1) & np.isfinite(scores)
        if not valid.any():
            return []
        boxes, scores = boxes[valid], scores[valid]
        # NMSBoxes принимает левый верхний угол, ширину и высоту.
        rects = np.column_stack((boxes[:, :2], size[valid]))
        keep = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), self.confidence, self.nms)
        return [Detection(tuple(boxes[i].tolist()), float(scores[i]))
                for i in np.asarray(keep).ravel()]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        image = self.set_input(frame)
        return self.process_output(self.inference(), image)


class Yolo(ModelWrapper):
    def candidates(self, outputs: tuple, count: int) -> tuple:
        if len(outputs) != 1 or outputs[0].shape != (1, count, 85):
            raise ValueError(f"Ожидался выход YOLO [1, {count}, 85]. Проверьте --model и --weights")
        rows = outputs[0][0]
        scores = rows[:, 4] * rows[:, 5 + self.car]
        ids = np.flatnonzero((scores > self.confidence) &
                             (rows[:, 5:].argmax(axis=1) == self.car))
        return ids, rows[ids, :4], scores[ids]

    @staticmethod
    def corners(center: np.ndarray, size: np.ndarray) -> np.ndarray:
        return np.column_stack((center - size / 2, center + size / 2))


class YOLOv5n(Yolo):
    spec = InputSpec(640, center=True, rgb=True, scale=1 / 255)

    def decode(self, outputs: tuple) -> tuple:
        # В данном экспорте преобразование якорей уже выполнено внутри ONNX.
        _, coords, scores = self.candidates(outputs, 25200)
        return self.corners(coords[:, :2], coords[:, 2:]), scores


class YOLOXTiny(Yolo):
    spec = InputSpec(416, center=False, rgb=False)

    def __init__(self, *args):
        super().__init__(*args)
        levels = []
        for stride in (8, 16, 32):
            side = self.spec.size // stride
            y, x = np.indices((side, side))
            levels.append(np.column_stack((x.ravel(), y.ravel(), np.full(x.size, stride))))
        self.grid = np.vstack(levels)

    def decode(self, outputs: tuple) -> tuple:
        ids, coords, scores = self.candidates(outputs, len(self.grid))
        cells = self.grid[ids]
        stride = cells[:, 2:3]
        center = (coords[:, :2] + cells[:, :2]) * stride
        size = np.exp(coords[:, 2:]) * stride
        return self.corners(center, size), scores


class NanoDetPlus(ModelWrapper):
    spec = InputSpec(416, center=True, rgb=True, padding=0,
                     mean=(103.53, 116.28, 123.675), std=(57.375, 57.12, 58.395))

    def decode(self, outputs: tuple) -> tuple:
        """Восстанавливает четыре расстояния до сторон рамки из распределений."""
        heads = {a.shape[1:]: a[0] for a in outputs if a.ndim == 3 and a.shape[0] == 1}
        boxes, scores = [], []
        for stride in (8, 16, 32):
            side = self.spec.size // stride
            count = side * side
            if (count, 80) not in heads or (count, 32) not in heads:
                raise ValueError("Ожидается NanoDet-Plus 416 из OpenCV Zoo")
            car_scores = heads[count, 80][:, self.car]
            ids = np.flatnonzero(car_scores > self.confidence)
            # У каждой стороны 8 логитов. Вычитание максимума стабилизирует softmax.
            logits = heads[count, 32][ids].reshape(len(ids), 4, 8)
            weights = np.exp(logits - logits.max(axis=2, keepdims=True))
            weights /= weights.sum(axis=2, keepdims=True)
            offsets = stride * (weights @ np.arange(8, dtype=np.float32))
            y, x = np.divmod(ids, side)
            points = np.column_stack((x, y)) * stride + (stride - 1) / 2
            boxes.append(np.column_stack((points - offsets[:, :2], points + offsets[:, 2:])))
            scores.append(car_scores[ids])
        return np.vstack(boxes), np.concatenate(scores)


MODELS = {"yolov5n": YOLOv5n, "yolox_tiny": YOLOXTiny, "nanodet": NanoDetPlus}
