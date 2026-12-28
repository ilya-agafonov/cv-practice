from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    label: str
    confidence: float


# Читает BGR изображение
def read_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл изображения не найден: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Пустой файл изображения: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return image

def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        raise ValueError(f"Неподдерживаемое расширение для сохранения изображения: {path}")
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"Не удалось закодировать изображение: {path}")
    encoded.tofile(path)


# Читает имена классов из файла, по одному на строку
def read_classnames(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл с именами классов не найден: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    names = [name for name in names if name]
    if not names:
        raise ValueError(f"Файл с именами классов пуст: {path}")
    if len(names) != len({name.lower() for name in names}):
        raise ValueError(f"В файле с именами классов есть повторяющиеся названия: {path}")
    return names


# Подготовленное изображение с геометрией letterbox для перевода координат обратно.
class Image:
    def __init__(self, frame: np.ndarray, size: int, *, centered: bool = True, fill: int = 114):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Ожидается цветное изображение BGR (H, W, 3)")
        if size <= 0:
            raise ValueError("Размер входа модели должен быть положительным")

        self.original_height, self.original_width = frame.shape[:2]
        self.size = int(size)
        ratio = self.size / max(self.original_height, self.original_width)
        if centered:
            resized_width = max(1, int(round(self.original_width * ratio)))
            resized_height = max(1, int(round(self.original_height * ratio)))
        else:
            resized_width = max(1, int(self.original_width * ratio))
            resized_height = max(1, int(self.original_height * ratio))

        self.scale_x = resized_width / self.original_width
        self.scale_y = resized_height / self.original_height
        self.left = (self.size - resized_width) // 2 if centered else 0
        self.top = (self.size - resized_height) // 2 if centered else 0

        self.pixels = np.full((self.size, self.size, 3), fill, dtype=np.uint8)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        self.pixels[self.top:self.top + resized_height, self.left:self.left + resized_width] = resized

    # Формирует четырехмерный тензор float32 [1, 3, size, size] для cv2.dnn
    def blob(self, *, rgb: bool = False, scale: float = 1.0) -> np.ndarray:
        return cv2.dnn.blobFromImage(self.pixels, scalefactor=scale, swapRB=rgb)

    # Переводит рамки [x1, y1, x2, y2] из входа модели в пиксели исходного кадра
    def restore(self, boxes: np.ndarray) -> np.ndarray:
        result = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if result.size == 0:
            return result.reshape(0, 4)
        result[:, 0::2] = (result[:, 0::2] - self.left) / self.scale_x
        result[:, 1::2] = (result[:, 1::2] - self.top) / self.scale_y
        result[:, 0::2] = np.clip(result[:, 0::2], 0.0, self.original_width)
        result[:, 1::2] = np.clip(result[:, 1::2], 0.0, self.original_height)
        return result
