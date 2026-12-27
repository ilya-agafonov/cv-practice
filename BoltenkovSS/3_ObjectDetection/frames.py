import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from image_io import IMAGE_EXTENSIONS, read_image, save_image


VIDEO_CODECS = {".avi": "MJPG", ".mp4": "mp4v"}


@dataclass
class Frame:
    id: int
    image: np.ndarray
    name: str | None = None


def natural_order(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name.casefold())
    return [int(part) if part.isdecimal() else part for part in parts]


class FrameReader(ABC):
    fps = 25.0

    @staticmethod
    def create(path: Path, first_id: int | None = None) -> "FrameReader":
        if path.is_dir():
            return DirectoryFrameReader(path, first_id)
        return VideoFrameReader(path, first_id or 0)

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        pass

    def batches(self, size: int) -> Iterator[list[Frame]]:
        if size < 1:
            raise ValueError("Batch size must be positive")
        frames = iter(self)
        while batch := list(islice(frames, size)):
            yield batch

    def release(self) -> None:
        pass

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class DirectoryFrameReader(FrameReader):
    frame_ids: Sequence[int]

    def __init__(self, path: Path, first_id: int | None = None):
        self.paths = sorted(
            (file for file in path.iterdir()
             if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS),
            key=natural_order,
        )
        if not self.paths:
            raise ValueError(f"No images found in {path}")
        if first_id is None and all(file.stem.isdecimal() for file in self.paths):
            self.frame_ids = [int(file.stem) for file in self.paths]
            if len(set(self.frame_ids)) != len(self.paths):
                raise ValueError(f"Duplicate numeric frame IDs in {path}")
        else:
            start = first_id or 0
            self.frame_ids = range(start, start + len(self.paths))

    def __iter__(self) -> Iterator[Frame]:
        for frame_id, file in zip(self.frame_ids, self.paths):
            yield Frame(frame_id, read_image(file), file.name)


class VideoFrameReader(FrameReader):
    def __init__(self, path: Path, first_id: int = 0):
        self.path = path
        self.first_id = first_id
        self.next_id = first_id
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.release()
            raise OSError(f"Cannot open video: {path}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if math.isfinite(fps) and fps > 0:
            self.fps = fps

    def __iter__(self) -> Iterator[Frame]:
        while True:
            has_frame, image = self.capture.read()
            if not has_frame:
                break
            frame = Frame(self.next_id, image)
            self.next_id += 1
            yield frame
        if self.next_id == self.first_id:
            raise ValueError(f"No readable frames in {self.path}")

    def release(self) -> None:
        self.capture.release()


class FrameWriter(ABC):
    @staticmethod
    def create(path: Path, fps: float) -> "FrameWriter":
        extension = "" if path.is_dir() else path.suffix.lower()
        if extension in VIDEO_CODECS:
            return VideoFrameWriter(path, fps, VIDEO_CODECS[extension])
        if extension in IMAGE_EXTENSIONS:
            raise ValueError("A sequence requires an output directory or an AVI/MP4 file")
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, frame: Frame) -> None:
        pass

    def write_batch(self, frames: Iterable[Frame]) -> None:
        for frame in frames:
            self.write(frame)

    def write_all(self, frames: Iterable[Frame]) -> None:
        with self:
            self.write_batch(frames)

    def release(self) -> None:
        pass

    def __enter__(self) -> "FrameWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, frame: Frame) -> None:
        name = frame.name or f"{frame.id:06d}.jpg"
        save_image(self.path / name, frame.image)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path: Path, fps: float, codec: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self.codec = codec
        self.writer = None
        self.size = None

    def write(self, frame: Frame) -> None:
        height, width = frame.image.shape[:2]
        size = (width, height)
        if self.size is not None and size != self.size:
            raise ValueError("All frames must have the same size for video output")

        # The video encoders expect even dimensions.
        pad_right, pad_bottom = width % 2, height % 2
        if self.writer is None:
            writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*self.codec), self.fps,
                (width + pad_right, height + pad_bottom),
            )
            if not writer.isOpened():
                writer.release()
                raise OSError(f"Cannot open video for writing: {self.path}")
            self.writer = writer
            self.size = size
        image = frame.image
        if pad_right or pad_bottom:
            image = cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE)
        self.writer.write(image)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
