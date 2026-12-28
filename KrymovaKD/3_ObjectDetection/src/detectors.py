from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.io_utils import Image


@dataclass
class Detection:
    """Результат одного обнаружения объекта на кадре."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_name: str

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


class ModelWrapper(ABC):
    """Абстрактная обёртка над ONNX-моделью детектирования в OpenCV DNN."""

    input_size: Tuple[int, int] = (640, 640)
    scale_factor: float = 1.0 / 255.0
    swap_rb: bool = True
    center_pad: bool = True

    def __init__(
        self,
        weights_path: str | Path,
        class_names: List[str],
        target_class: str = "car",
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ) -> None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Файл весов модели не найден: {path}")

        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.class_names = [c.lower() for c in class_names]
        self.target_class = target_class.lower()
        if self.target_class not in self.class_names:
            raise ValueError(f"Целевой класс '{target_class}' отсутствует в списке классов")
        self.target_class_id = self.class_names.index(self.target_class)

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self._current_image: Optional[Image] = None

    def set_input(self, frame: np.ndarray) -> None:
        """Предобработка кадра и передача входного тензора в сеть."""
        self._current_image = Image(
            frame=frame,
            target_size=self.input_size,
            scale_factor=self.scale_factor,
            swap_rb=self.swap_rb,
            center_pad=self.center_pad,
        )
        self.net.setInput(self._current_image.blob)

    def inference(self) -> np.ndarray:
        """Выполнение прямого прохода нейронной сети."""
        return self.net.forward()

    @abstractmethod
    def _decode_raw_output(self, raw_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Декодирование сырого выхода сети.
        Возвращает:
            boxes_xywh: массив (N, 4) с [cx, cy, w, h] в координатах входа сети;
            class_scores: массив (N, num_classes) с итоговыми уверенностями по классам.
        """

    def process_output(self, raw_output: np.ndarray) -> List[Detection]:
        """Постобработка: декодирование, фильтрация по классу CAR, пересчёт координат и NMS."""
        if self._current_image is None:
            raise RuntimeError("Сначала необходимо вызвать set_input(frame)")

        boxes_xywh, class_scores = self._decode_raw_output(raw_output)

        # Отбираем предсказания, где максимальный класс — CAR и уверенность выше порога
        best_class_ids = np.argmax(class_scores, axis=1)
        car_scores = class_scores[:, self.target_class_id]
        mask = (best_class_ids == self.target_class_id) & (car_scores >= self.conf_threshold)

        if not np.any(mask):
            return []

        filtered_xywh = boxes_xywh[mask]
        filtered_scores = car_scores[mask]

        # Перевод в координаты исходного изображения (x1, y1, x2, y2)
        boxes_xyxy = self._current_image.to_original_coords(filtered_xywh)

        # Отсеиваем вырожденные рамки
        widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        valid = (widths > 1.0) & (heights > 1.0)
        boxes_xyxy = boxes_xyxy[valid]
        filtered_scores = filtered_scores[valid]

        if len(boxes_xyxy) == 0:
            return []

        # Подавление немаксимумов (NMS) в формате [x, y, w, h]
        nms_boxes = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
            for b in boxes_xyxy
        ]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            filtered_scores.tolist(),
            self.conf_threshold,
            self.nms_threshold,
        )

        detections: List[Detection] = []
        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                x1, y1, x2, y2 = boxes_xyxy[idx]
                detections.append(
                    Detection(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        score=float(filtered_scores[idx]),
                        class_name="CAR",
                    )
                )
        return detections


class YoloV8Detector(ModelWrapper):
    """Детектор для моделей семейства YOLOv8 (выход [1, 84, N])."""

    input_size = (640, 640)
    scale_factor = 1.0 / 255.0
    swap_rb = True
    center_pad = True

    def _decode_raw_output(self, raw_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1:
            raise ValueError(f"Некорректная форма выхода YOLOv8: {raw_output.shape}")
        # Транспонируем (1, 84, N) -> (N, 84)
        preds = raw_output[0].T
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        return boxes_xywh, class_scores


class YoloV5Detector(ModelWrapper):
    """Детектор для моделей семейства YOLOv5 (выход [1, N, 85])."""

    input_size = (640, 640)
    scale_factor = 1.0 / 255.0
    swap_rb = True
    center_pad = True

    def _decode_raw_output(self, raw_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[2] < 6:
            raise ValueError(f"Некорректная форма выхода YOLOv5: {raw_output.shape}")
        preds = raw_output[0]
        boxes_xywh = preds[:, :4]
        obj_conf = preds[:, 4:5]
        class_scores = preds[:, 5:] * obj_conf
        return boxes_xywh, class_scores


class YoloXDetector(ModelWrapper):
    """Детектор для моделей семейства YOLOX (выход [1, 8400, 85], без нормализации входа)."""

    input_size = (640, 640)
    scale_factor = 1.0  # YOLOX ожидает пиксели в диапазоне [0, 255]
    swap_rb = True
    center_pad = False  # Выравнивание по левому верхнему углу

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._grids, self._strides = self._build_grids((8, 16, 32))

    def _build_grids(self, strides: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
        grids_list = []
        strides_list = []
        w_in, h_in = self.input_size
        for s in strides:
            gw, gh = w_in // s, h_in // s
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32)
            grids_list.append(grid)
            strides_list.append(np.full((grid.shape[0], 1), s, dtype=np.float32))
        return np.vstack(grids_list), np.vstack(strides_list)

    def _decode_raw_output(self, raw_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[1] != len(self._grids):
            raise ValueError(f"Некорректная форма выхода YOLOX: {raw_output.shape}")
        preds = raw_output[0]
        cx_cy = (preds[:, :2] + self._grids) * self._strides
        w_h = np.exp(preds[:, 2:4]) * self._strides
        boxes_xywh = np.hstack([cx_cy, w_h])
        class_scores = preds[:, 5:] * preds[:, 4:5]
        return boxes_xywh, class_scores


DETECTOR_REGISTRY = {
    "yolov8": YoloV8Detector,
    "yolov5": YoloV5Detector,
    "yolox": YoloXDetector,
}


def create_detector(
    model_type: str,
    weights_path: str | Path,
    class_names: List[str],
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
) -> ModelWrapper:
    if model_type not in DETECTOR_REGISTRY:
        raise ValueError(f"Неизвестный тип модели: {model_type}. Доступны: {list(DETECTOR_REGISTRY)}")
    cls = DETECTOR_REGISTRY[model_type]
    return cls(
        weights_path=weights_path,
        class_names=class_names,
        target_class="car",
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
    )