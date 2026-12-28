from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def to_system_path(path: str | Path) -> str:
    p = str(Path(path).resolve())
    if os.name == "nt" and len(p) >= 240 and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def list_image_files(root: str | Path) -> list[Path]:
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file() and is_image_file(p)]
    return sorted(files)


def read_image(path: str | Path) -> np.ndarray:

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Изображение не найдено: {p}")

    sys_path = to_system_path(p)
    data = np.fromfile(sys_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # всегда 3 канала BGR
    if img is None:
        raise ValueError(f"Не удалось декодировать изображение: {p}")
    return img