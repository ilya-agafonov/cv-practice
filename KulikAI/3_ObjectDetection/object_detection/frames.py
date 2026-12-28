from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from .utils import read_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Frame:
    frame_id: int
    pixels: np.ndarray


class FrameReader(ABC):
    fps: float = 25.0

    @staticmethod
    def create(path: Path) -> FrameReader:
        if path.is_dir():
            return DirectoryFrameReader(path)
        if not path.is_file():
            raise FileNotFoundError(f"Input not found: {path}")
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            raise ValueError("Use image mode for a single image")
        return VideoFrameReader(path)

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        """Yield one frame at a time in sequence order."""

    def batches(self, batch_size: int) -> Iterator[list[Frame]]:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        frames = iter(self)
        while batch := list(islice(frames, batch_size)):
            yield batch

    def release(self) -> None:
        """Release resources held by the reader."""


class DirectoryFrameReader(FrameReader):
    def __init__(self, path: Path):
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(f"No images in {path}")
        # A numeric suffix preserves source IDs even for sequences with gaps.
        numbers = [re.search(r"(\d+)$", p.stem) for p in paths]
        if all(numbers):
            self.files = sorted((int(number.group()), p) for number, p in zip(numbers, paths))
            if len({index for index, _ in self.files}) != len(paths):
                raise ValueError(f"Duplicate frame numbers in {path}")
        else:
            self.files = list(enumerate(paths))

    def __iter__(self) -> Iterator[Frame]:
        for index, path in self.files:
            yield Frame(index, read_image(path))


class VideoFrameReader(FrameReader):
    def __init__(self, path: Path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise OSError(f"Cannot open video: {path}")
        rate = self.capture.get(cv2.CAP_PROP_FPS)
        if rate > 0 and np.isfinite(rate):
            self.fps = rate

    def __iter__(self) -> Iterator[Frame]:
        index = 0
        while True:
            ok, pixels = self.capture.read()
            if not ok:
                break
            yield Frame(index, pixels)
            index += 1
        if not index:
            raise ValueError("Video contains no readable frames")

    def release(self) -> None:
        self.capture.release()


def save_image(path: Path, pixels: np.ndarray) -> None:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), pixels)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


class FrameWriter(ABC):
    @staticmethod
    def create(path: Path, fps: float) -> FrameWriter:
        if path.is_dir() or not path.suffix:
            return DirectoryFrameWriter(path)
        if path.suffix.lower() in {".avi", ".mp4"}:
            return VideoFrameWriter(path, fps)
        raise ValueError("Use an output directory, .mp4 or .avi for a sequence")

    @abstractmethod
    def write(self, frame: Frame) -> None:
        """Write one annotated frame."""

    def write_batch(self, frames: Iterable[Frame]) -> None:
        for frame in frames:
            self.write(frame)

    def write_all(self, batches: Iterable[list[Frame]]) -> None:
        try:
            for batch in batches:
                self.write_batch(batch)
        finally:
            self.release()

    def release(self) -> None:
        """Flush any pending output and close the writer."""


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def write(self, frame: Frame) -> None:
        save_image(self.path / f"{frame.frame_id:06d}.jpg", frame.pixels)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = fps
        self.writer = None
        self.size = None
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, frame: Frame) -> None:
        size = frame.pixels.shape[1::-1]
        if self.writer is None:
            self.size = size
            codec = "mp4v" if self.path.suffix.lower() == ".mp4" else "MJPG"
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Cannot write video: {self.path}")
        if size != self.size:
            raise ValueError("All frames in an output video must have the same size")
        self.writer.write(frame.pixels)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
