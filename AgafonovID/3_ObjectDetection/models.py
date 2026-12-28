from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from image_utils import Detection, Image


# Переводит рамки из формата (cx, cy, w, h) в (x1, y1, x2, y2)
def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            boxes[:, 0] - boxes[:, 2] / 2.0,
            boxes[:, 1] - boxes[:, 3] / 2.0,
            boxes[:, 0] + boxes[:, 2] / 2.0,
            boxes[:, 1] + boxes[:, 3] / 2.0,
        )
    ).astype(np.float32)


# Базовая обертка над ONNX-моделью, загружаемой через OpenCV DNN
class ModelWrapper(ABC):
    input_size: int

    def __init__(
        self,
        weights: str | Path,
        class_names: list[str],
        target: str = "car",
        confidence: float = 0.25,
        nms: float = 0.45,
    ):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Файл весов не найден: {weights}. Скачайте модель в models/ или укажите --weights."
            )
        if not 0.0 < confidence <= 1.0:
            raise ValueError("Порог уверенности должен быть в интервале (0, 1]")
        if not 0.0 < nms <= 1.0:
            raise ValueError("Порог NMS должен быть в интервале (0, 1]")

        lowered = [name.strip().lower() for name in class_names]
        if target.lower() not in lowered:
            raise ValueError(f"Класс '{target}' отсутствует в файле с именами классов")
        self.class_id = lowered.index(target.lower())
        self.class_count = len(lowered)
        self.target_label = target.upper()
        self.confidence = float(confidence)
        self.nms = float(nms)

        try:
            self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        except cv2.error as error:
            raise ValueError(f"Не удалось загрузить ONNX-модель {weights}: {error}") from error

    # Готовит вход модели и возвращает Image с геометрией преобразования.
    @abstractmethod
    def set_input(self, frame: np.ndarray) -> Image:
        raise NotImplementedError

    # Выполняет прямой проход сети.
    def inference(self) -> np.ndarray:
        return self.net.forward()

    # Декодирует выход сети в рамки [x1, y1, x2, y2] и оценки класса car.
    @abstractmethod
    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    # Восстанавливает координаты в исходном кадре и применяет NMS.
    def process_output(self, output: np.ndarray, image: Image) -> list[Detection]:
        boxes, scores = self.decode(output)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(boxes) == 0:
            return []

        boxes = image.restore(boxes)
        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes[:, 0] > 0) & (sizes[:, 1] > 0)
        boxes = boxes[valid]
        scores = scores[valid]
        if len(boxes) == 0:
            return []

        rectangles = np.hstack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
        indices = cv2.dnn.NMSBoxes(
            rectangles.tolist(),
            scores.tolist(),
            float(self.confidence),
            float(self.nms),
        )
        indices = np.asarray(indices).reshape(-1)
        detections = [
            Detection(
                box=tuple(float(value) for value in boxes[index]),
                label=self.target_label,
                confidence=float(scores[index]),
            )
            for index in indices
        ]
        detections.sort(key=lambda detection: detection.confidence, reverse=True)
        return detections

    # Полный проход: препроцессинг, инференс и постпроцессинг.
    def detect(self, frame: np.ndarray) -> list[Detection]:
        image = self.set_input(frame)
        output = self.inference()
        return self.process_output(output, image)


# YOLOv5s: letterbox 640, RGB, /255, выход [1, 25200, 85].
class YOLOv5(ModelWrapper):
    input_size = 640

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, self.input_size, centered=True, fill=114)
        self.net.setInput(image.blob(rgb=True, scale=1.0 / 255.0))
        return image

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 5 + self.class_count:
            raise ValueError(
                f"Ожидался выход YOLOv5 [1, N, {5 + self.class_count}], получено {output.shape}"
            )
        rows = output[0].astype(np.float32)
        class_scores = rows[:, 5:] * rows[:, 4:5]
        scores = class_scores[:, self.class_id]
        keep = (class_scores.argmax(axis=1) == self.class_id) & (scores > self.confidence)
        if not np.any(keep):
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32)
        return _cxcywh_to_xyxy(rows[keep, :4]), scores[keep].astype(np.float32)


# YOLOX-Tiny: letterbox 416 от левого верхнего угла, BGR 0..255, выход [1, 3549, 85].
class YOLOX(ModelWrapper):
    input_size = 416
    strides = (8, 16, 32)

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, self.input_size, centered=False, fill=114)
        self.net.setInput(image.blob(rgb=False, scale=1.0))
        return image

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 5 + self.class_count:
            raise ValueError(
                f"Ожидался выход YOLOX [1, N, {5 + self.class_count}], получено {output.shape}"
            )
        rows = output[0].astype(np.float32)
        expected_rows = sum((self.input_size // stride) ** 2 for stride in self.strides)
        if len(rows) != expected_rows:
            raise ValueError(
                f"Ожидалось {expected_rows} кандидатов для входа {self.input_size}x{self.input_size}, "
                f"получено {len(rows)}. Проверьте --weights."
            )

        # В официальном экспорте ONNX координаты не декодированы:
        # первые четыре значения являются смещениями относительно сетки.
        class_scores = rows[:, 5:] * rows[:, 4:5]
        scores = class_scores[:, self.class_id]
        indices = np.flatnonzero(
            (class_scores.argmax(axis=1) == self.class_id) & (scores > self.confidence)
        )
        if indices.size == 0:
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32)

        centers = rows[indices, :4].copy()
        start = 0
        for stride in self.strides:
            side = self.input_size // stride
            end = start + side * side
            mask = (indices >= start) & (indices < end)
            if np.any(mask):
                positions = indices[mask] - start
                grid_x = positions % side
                grid_y = positions // side
                stride_boxes = centers[mask]
                stride_boxes[:, 0] = (stride_boxes[:, 0] + grid_x) * stride
                stride_boxes[:, 1] = (stride_boxes[:, 1] + grid_y) * stride
                stride_boxes[:, 2] = np.exp(stride_boxes[:, 2]) * stride
                stride_boxes[:, 3] = np.exp(stride_boxes[:, 3]) * stride
                centers[mask] = stride_boxes
            start = end

        return _cxcywh_to_xyxy(centers), scores[indices].astype(np.float32)


# YOLO11s: letterbox 640, RGB, /255, выход [1, 84, 8400].
class YOLO11(ModelWrapper):
    input_size = 640

    def set_input(self, frame: np.ndarray) -> Image:
        image = Image(frame, self.input_size, centered=True, fill=114)
        self.net.setInput(image.blob(rgb=True, scale=1.0 / 255.0))
        return image

    def decode(self, output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 4 + self.class_count:
            raise ValueError(
                f"Ожидался выход YOLO11 [1, {4 + self.class_count}, N], получено {output.shape}"
            )
        rows = output[0].astype(np.float32).T
        class_scores = rows[:, 4:]
        scores = class_scores[:, self.class_id]
        keep = (class_scores.argmax(axis=1) == self.class_id) & (scores > self.confidence)
        if not np.any(keep):
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32)
        return _cxcywh_to_xyxy(rows[keep, :4]), scores[keep].astype(np.float32)


MODELS: dict[str, type[ModelWrapper]] = {
    "yolov5s": YOLOv5,
    "yolox_tiny": YOLOX,
    "yolo11s": YOLO11,
}
