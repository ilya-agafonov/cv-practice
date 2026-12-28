from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Iterator

import cv2
import numpy as np



def read_image(path: str) -> np.ndarray:

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return img


class FrameReader(ABC):

    def __init__(self, step: int = 1):
        if step < 1:
            raise ValueError("step должен быть >= 1")
        self.step = step
        self._frame_id = -1  

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def release(self) -> None:
        ...

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()

    @staticmethod
    def create(path: str, step: int = 1) -> "FrameReader":
        if os.path.isdir(path):
            return DirectoryFrameReader(path, step=step)
        if os.path.isfile(path):
            return VideoFrameReader(path, step=step)
        raise FileNotFoundError(path)


class DirectoryFrameReader(FrameReader):

    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, directory: str, step: int = 1):
        super().__init__(step=step)
        self.directory = directory
        files = sorted(
            f for f in os.listdir(directory)
            if os.path.splitext(f)[1].lower() in self.IMG_EXTS
        )
        self._files = files[::step]
        self._ids = [self._parse_id(f) for f in self._files]

    @staticmethod
    def _parse_id(filename: str) -> int:
        stem = os.path.splitext(filename)[0]
        try:
            return int(stem)
        except ValueError:
            return -1

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for idx, fname in enumerate(self._files):
            frame_id = self._ids[idx]
            if frame_id < 0:
                frame_id = idx * self.step
            img = read_image(os.path.join(self.directory, fname))
            self._frame_id = frame_id
            yield frame_id, img

    def __len__(self) -> int:
        return len(self._files)

    def release(self) -> None:
        pass  


class VideoFrameReader(FrameReader):

    def __init__(self, video_path: str, step: int = 1):
        super().__init__(step=step)
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        idx = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            if idx % self.step == 0:
                self._frame_id = idx
                yield idx, frame
            idx += 1

    def __len__(self) -> int:
        if self.total <= 0:
            return 0
        return (self.total + self.step - 1) // self.step

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FrameWriter(ABC):

    @abstractmethod
    def write(self, image: np.ndarray, frame_id: int) -> None: ...

    def write_batch(self, frames: list[tuple[int, np.ndarray]]) -> None:
        for frame_id, img in frames:
            self.write(img, frame_id)

    def write_all(self, frames: list[tuple[int, np.ndarray]]) -> None:
        self.write_batch(frames)

    @abstractmethod
    def release(self) -> None: ...

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()

    @staticmethod
    def create(output: str, fps: float = 25.0, size: tuple[int, int] | None = None) -> "FrameWriter":

        VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}
        _, ext = os.path.splitext(output)
        if ext.lower() in VIDEO_EXTS:
            return VideoFrameWriter(output, fps=fps, size=size)
        return DirectoryFrameWriter(output)


class DirectoryFrameWriter(FrameWriter):

    def __init__(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.directory = directory

    def write(self, image: np.ndarray, frame_id: int) -> None:
        path = os.path.join(self.directory, f"{frame_id:06d}.jpg")
        cv2.imwrite(path, image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    def release(self) -> None:
        pass


class VideoFrameWriter(FrameWriter):

    def __init__(self, path: str, fps: float = 25.0, size: tuple[int, int] | None = None):
        if size is None:
            raise ValueError("VideoFrameWriter требует size=(w, h)")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        fourcc_str = "MJPG" if ext == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        self.writer = cv2.VideoWriter(path, fourcc, fps, size)
        if not self.writer.isOpened():
            raise ValueError(f"Не удалось открыть VideoWriter: {path}")
        self.path = path
        self.size = size

    def write(self, image: np.ndarray, frame_id: int) -> None:
        if image.shape[1] != self.size[0] or image.shape[0] != self.size[1]:
            image = cv2.resize(image, self.size)
        self.writer.write(image)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None