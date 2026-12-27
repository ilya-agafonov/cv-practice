import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


class DataLoader(ABC):
    @abstractmethod
    def load(self, split: str) -> list[Sample]:
        """Return image paths with their class labels."""


class LandmarkDataLoader(DataLoader):
    def __init__(self, root: Path):
        self.root = root

    def load(self, split: str) -> list[Sample]:
        split_path = self.root / split
        if not split_path.is_dir():
            raise FileNotFoundError(f"Dataset split not found: {split_path}")

        samples = []
        for source in ("ExtDataset", "NNSUDataset"):
            source_path = split_path / source
            if not source_path.is_dir():
                logging.warning("Dataset source not found: %s", source_path)
                continue
            for class_path in sorted(source_path.iterdir()):
                if not class_path.is_dir():
                    continue
                for path in sorted(class_path.rglob("*")):
                    if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
                        samples.append(Sample(path, class_path.name))

        if not samples:
            raise ValueError(f"No labeled images found in {split_path}")
        return samples


def read_image(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def decoded_samples(samples: list[Sample]) -> Iterator[tuple[np.ndarray, str]]:
    for index, sample in enumerate(samples, start=1):
        if index % 100 == 0:
            logging.info("Processing image %d/%d", index, len(samples))
        yield read_image(sample.path), sample.label
