"""Чтение изображений и преобразование координат для OpenCV DNN."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    """Чтение через байтовый буфер поддерживает кириллицу в пути."""
    data = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return frame


def read_classnames(path: Path) -> list[str]:
    names = [s.strip().lower() for s in path.read_text(encoding="utf-8-sig").splitlines()]
    if len(names) != 80 or len(set(names)) != 80 or "" in names or "car" not in names:
        raise ValueError("Нужны 80 уникальных классов COCO, включая car, по одному в строке")
    return names


@dataclass(frozen=True)
class InputSpec:
    """Геометрия кадра и преобразование каналов задаются независимо."""
    size: int
    center: bool
    rgb: bool
    padding: int = 114
    scale: float = 1.0
    mean: tuple = (0., 0., 0.)
    std: tuple = (1., 1., 1.)


class Image:
    def __init__(self, frame: np.ndarray, spec: InputSpec):
        height, width = frame.shape[:2]
        ratio = spec.size / max(width, height)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        dx, dy = spec.size - w, spec.size - h
        x, y = (dx // 2, dy // 2) if spec.center else (0, 0)
        padded = cv2.copyMakeBorder(cv2.resize(frame, (w, h)), y, dy-y, x, dx-x,
                                    cv2.BORDER_CONSTANT, value=(spec.padding,) * 3)
        self.blob = cv2.dnn.blobFromImage(padded, scalefactor=spec.scale, swapRB=spec.rgb)
        self.blob -= np.asarray(spec.mean, np.float32).reshape(1, 3, 1, 1)
        self.blob /= np.asarray(spec.std, np.float32).reshape(1, 3, 1, 1)
        # После округления коэффициенты по осям могут немного отличаться.
        self.offset = np.array([x, y] * 2)
        self.ratio = np.array([w / width, h / height] * 2)
        self.bounds = np.array([width, height] * 2)

    def restore(self, boxes: np.ndarray) -> np.ndarray:
        """Возвращает углы рамок в систему координат исходного кадра."""
        return np.clip((boxes - self.offset) / self.ratio, 0, self.bounds)