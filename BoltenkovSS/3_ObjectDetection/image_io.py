from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


def read_classnames(path: Path) -> list[str]:
    names = path.read_text(encoding="utf-8-sig").splitlines()
    names = [name.strip().casefold() for name in names]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError(f"Expected distinct class names, one per line: {path}")
    return names


@dataclass
class Image:
    pixels: np.ndarray

    def letterbox(
        self, size: tuple[int, int], centered: bool, pixel_scale: float
    ) -> tuple[np.ndarray, tuple[int, int], tuple[float, float]]:
        """Return the input blob, padding offset and resize factors for x and y."""
        height, width = self.pixels.shape[:2]
        target_width, target_height = size
        ratio = min(target_width / width, target_height / height)
        # YOLOX truncates the scaled dimensions in its reference preprocessing.
        round_dimension = round if centered else int
        new_width = max(1, round_dimension(width * ratio))
        new_height = max(1, round_dimension(height * ratio))
        extra_width = target_width - new_width
        extra_height = target_height - new_height
        left = extra_width // 2 if centered else 0
        top = extra_height // 2 if centered else 0

        resized = cv2.resize(self.pixels, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, extra_height - top, left, extra_width - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        blob = cv2.dnn.blobFromImage(padded, scalefactor=pixel_scale, swapRB=True)
        return blob, (left, top), (new_width / width, new_height / height)
