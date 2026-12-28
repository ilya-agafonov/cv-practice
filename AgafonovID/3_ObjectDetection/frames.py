from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from image_utils import read_image, save_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


# Абстрактный источник кадров: видеофайл или директория с изображениями.
class FrameReader(ABC):
    fps: float = 25.0

    # Создает подходящий reader по типу входного пути.
    @staticmethod
    def create(path: str | Path, start: int = 0, max_frames: int | None = None) -> "FrameReader":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Входной путь не найден: {path}")
        if start < 0:
            raise ValueError("Начальный кадр не может быть отрицательным")
        if max_frames is not None and max_frames < 1:
            raise ValueError("Количество кадров должно быть положительным")
        if path.is_dir():
            return DirectoryFrameReader(path, start=start, max_frames=max_frames)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameReader(path, start=start, max_frames=max_frames)
        raise ValueError(
            f"Режим video/validate ожидает видеофайл или директорию с кадрами: {path}"
        )

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        raise NotImplementedError

    # Группирует кадры в небольшие пачки для чтения и записи.
    def batches(self, batch_size: int) -> Iterator[list[tuple[int, np.ndarray]]]:
        if batch_size < 1:
            raise ValueError("Размер пачки должен быть положительным")
        batch: list[tuple[int, np.ndarray]] = []
        for item in self:
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def release(self) -> None:
        pass


# Читает кадры из директории с изображениями в порядке номеров файлов.
class DirectoryFrameReader(FrameReader):
    def __init__(self, path: str | Path, start: int = 0, max_frames: int | None = None):
        path = Path(path)
        files = sorted(
            file for file in path.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"В директории нет изображений: {path}")

        if all(file.stem.isdigit() for file in files):
            numbered = sorted(((int(file.stem), file) for file in files), key=lambda item: (item[0], item[1].name))
            items = numbered
        else:
            items = list(enumerate(files))

        if start:
            items = [item for item in items if item[0] >= start]
        if max_frames is not None:
            items = items[:max_frames]
        if not items:
            raise ValueError(f"После применения --start/--max-frames не осталось кадров в {path}")
        self.items = items

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for frame_id, path in self.items:
            yield frame_id, read_image(path)


# Читает кадры из видеофайла через cv2.VideoCapture.
class VideoFrameReader(FrameReader):
    def __init__(self, path: str | Path, start: int = 0, max_frames: int | None = None):
        self.path = Path(path)
        self.start = int(start)
        self.max_frames = max_frames
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл: {self.path}")
        fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else 25.0
        if self.start > 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start)
        self._released = False

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        frame_id = self.start
        produced = 0
        while True:
            if self.max_frames is not None and produced >= self.max_frames:
                break
            ok, frame = self.capture.read()
            if not ok:
                break
            yield frame_id, frame
            frame_id += 1
            produced += 1

    def release(self) -> None:
        if not self._released:
            self.capture.release()
            self._released = True


# Абстрактный получатель кадров: директория с изображениями или видеофайл.
class FrameWriter(ABC):
    # Создает подходящий writer по расширению выходного пути.
    @staticmethod
    def create(path: str | Path, fps: float = 25.0) -> "FrameWriter":
        path = Path(path)
        if path.exists() and path.is_dir():
            return DirectoryFrameWriter(path)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameWriter(path, fps=fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        raise NotImplementedError

    # Пакетная запись кадров.
    def write_batch(self, batch: Iterable[tuple[int, np.ndarray]]) -> None:
        for frame_id, frame in batch:
            self.write_frame(frame_id, frame)

    # Запись произвольной последовательности кадров.
    def write_all(self, frames: Iterable[tuple[int, np.ndarray]]) -> None:
        self.write_batch(frames)

    def release(self) -> None:
        pass


# Сохраняет каждый кадр отдельным JPEG-изображением.
class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path: str | Path):
        self.directory = Path(path)
        if self.directory.exists() and not self.directory.is_dir():
            raise ValueError(f"Для сохранения кадров ожидается директория: {self.directory}")
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        save_image(self.directory / f"{int(frame_id):06d}.jpg", frame)


# Записывает кадры в видеофайл.
class VideoFrameWriter(FrameWriter):
    def __init__(self, path: str | Path, fps: float = 25.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.writer: cv2.VideoWriter | None = None
        self.frame_size: tuple[int, int] | None = None

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if self.writer is None:
            codec = "XVID" if self.path.suffix.lower() == ".avi" else "mp4v"
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self.writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
            if not self.writer.isOpened():
                raise ValueError(f"Не удалось открыть видеофайл для записи: {self.path}")
            self.frame_size = (width, height)
        elif (width, height) != self.frame_size:
            raise ValueError(
                f"Размер кадра изменился при записи видео: было {self.frame_size}, стало {(width, height)}"
            )
        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
