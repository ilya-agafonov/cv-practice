from abc import ABC, abstractmethod
from itertools import islice
from pathlib import Path
from collections.abc import Iterator, Iterable
import re

import cv2
import numpy as np

from image_utils import read_image

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


Frame = tuple[int, np.ndarray]


class FrameReader(ABC):
    """Читает последовательность, удерживая в памяти одну пачку."""
    fps = 25.0

    @staticmethod
    def create(path: Path, start: int | None = None) -> 'FrameReader':
        if path.is_dir():
            return DirectoryFrameReader(path, start)
        return VideoFrameReader(path, start)

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        pass

    def batches(self, size: int) -> Iterator[list[Frame]]:
        stream = iter(self)
        while batch := list(islice(stream, size)):
            yield batch

    def release(self) -> None:
        pass


class DirectoryFrameReader(FrameReader):
    def __init__(self, path: Path, start: int | None):
        def natural_key(p: Path):
            return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]

        self.paths = sorted((p for p in path.iterdir() if p.is_file()
                             and p.suffix.lower() in IMAGES), key=natural_key)
        if not self.paths:
            raise ValueError(f"В каталоге {path} нет изображений")
        numeric = [p.stem.isdecimal() for p in self.paths]
        if start is None and any(numeric) and not all(numeric):
            raise ValueError("Разные форматы имён кадров. Задайте --start для нумерации")
        if start is None and all(numeric):
            self.ids = [int(p.stem) for p in self.paths]
        else:
            self.ids = list(range(start or 0, (start or 0) + len(self.paths)))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("В папке повторяются номера кадров")

    def __iter__(self) -> Iterator[Frame]:
        for index, path in zip(self.ids, self.paths):
            yield index, read_image(path)


class VideoFrameReader(FrameReader):
    def __init__(self, path: Path, start: int | None):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видео {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = 25.0
        self.start = start or 0

    def __iter__(self) -> Iterator[Frame]:
        index = self.start
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            yield index, frame
            index += 1

    def release(self) -> None:
        self.cap.release()


class FrameWriter(ABC):
    """Запись одного кадра, пачки или последовательности пачек."""

    @staticmethod
    def create(path: Path, fps: float) -> 'FrameWriter':
        if path.suffix.lower() in {".mp4", ".avi"}:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, index: int, frame: np.ndarray) -> None:
        pass

    def write_batch(self, batch: Iterable[Frame]) -> None:
        for index, frame in batch:
            self.write(index, frame)

    def write_all(self, batches: Iterable[list[Frame]]) -> None:
        try:
            for batch in batches:
                self.write_batch(batch)
        finally:
            self.release()

    def release(self) -> None:
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, index: int, frame: np.ndarray) -> None:
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise OSError("Ошибка кодирования JPEG")
        data.tofile(self.path / f"{index:06d}.jpg")


class VideoFrameWriter(FrameWriter):
    def __init__(self, path: Path, fps: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fps, self.writer = path, fps, None

    def write(self, index: int, frame: np.ndarray) -> None:
        size = frame.shape[1], frame.shape[0]
        if self.writer is None:
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.size = size
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec),
                                          self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Ошибка записи {self.path}")
        if size != self.size:
            raise ValueError("Размеры кадров в видео должны совпадать")
        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
