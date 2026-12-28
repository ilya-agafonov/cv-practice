from abc import ABC, abstractmethod

import cv2
import numpy as np


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return image


class DataLoader(ABC):
    @abstractmethod
    def load(self, split):
        pass


class ArchitectureDataLoader(DataLoader):
    sources = {"extdataset", "nnsudataset", "ext", "nnsu"}
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    def __init__(self, root):
        self.root = root

    def load(self, split):
        directory = self.root / split
        if split == "trainval" and not directory.exists():
            directory = self.root / "train"
        samples = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.extensions:
                continue
            parts = path.relative_to(directory).parts
            index = int(parts[0].lower() in self.sources)
            if len(parts) <= index + 1:
                raise ValueError(f"Отсутствует каталог класса для {path}")
            samples.append((path, parts[index]))
        if not samples:
            raise ValueError(f"В {directory} не найдено изображений")
        return samples
