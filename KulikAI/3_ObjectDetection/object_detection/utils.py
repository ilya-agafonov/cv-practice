from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    box: Box
    label: str
    confidence: float


def read_image(path: Path) -> np.ndarray:
    """Decode a BGR image, including files with non-ASCII names."""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if not data.size:
        raise ValueError(f"Empty image: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def read_classnames(path: Path) -> list[str]:
    names = [name.strip().upper() for name in path.read_text(encoding="utf-8-sig").splitlines()]
    if not names or not all(names) or len(names) != len(set(names)):
        raise ValueError(f"Expected one unique class per line in {path}")
    return names


class Image:
    """Keep the geometry of the padded input to map boxes back to the frame."""

    def __init__(self, frame: np.ndarray, size: int, *, centered: bool, fill: int):
        self.height, self.width = frame.shape[:2]
        ratio = size / max(self.height, self.width)
        rounding = round if centered else int
        width = max(1, rounding(self.width * ratio))
        height = max(1, rounding(self.height * ratio))
        self.scale_x = width / self.width
        self.scale_y = height / self.height
        self.left = (size - width) // 2 if centered else 0
        self.top = (size - height) // 2 if centered else 0
        self.pixels = np.full((size, size, 3), fill, dtype=np.uint8)
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        self.pixels[self.top:self.top + height, self.left:self.left + width] = resized

    def blob(self, *, rgb: bool, scale: float = 1.0, mean=None, std=None) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(self.pixels, scalefactor=scale, swapRB=rgb)
        if mean is not None:
            blob -= np.asarray(mean, dtype=np.float32)[None, :, None, None]
            blob /= np.asarray(std, dtype=np.float32)[None, :, None, None]
        return blob

    def restore(self, boxes: np.ndarray) -> np.ndarray:
        result = boxes.copy()
        result[:, 0::2] = np.clip((boxes[:, 0::2] - self.left) / self.scale_x, 0, self.width)
        result[:, 1::2] = np.clip((boxes[:, 1::2] - self.top) / self.scale_y, 0, self.height)
        return result
