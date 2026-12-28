from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".mpg", ".mpeg"}


def read_image(image_path: str | Path) -> np.ndarray:
    """Чтение изображения с поддержкой путей, содержащих кириллицу."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл изображения не найден: {path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return image


def read_classnames(classes_path: str | Path) -> List[str]:
    """Загрузка списка имён классов из текстового файла (по одному в строке)."""
    path = Path(classes_path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл с классами не найден: {path}")

    with path.open("r", encoding="utf-8-sig") as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f"Файл классов пуст: {path}")
    return names


class Image:
    """Класс предобработки изображения для OpenCV DNN и обратного пересчёта координат."""

    def __init__(
        self,
        frame: np.ndarray,
        target_size: Tuple[int, int] = (640, 640),
        scale_factor: float = 1.0 / 255.0,
        swap_rb: bool = True,
        center_pad: bool = True,
        pad_value: int = 114,
    ) -> None:
        self.original_frame = frame
        self.orig_h, self.orig_w = frame.shape[:2]
        self.target_w, self.target_h = target_size
        self.scale_factor = scale_factor
        self.swap_rb = swap_rb
        self.center_pad = center_pad
        self.pad_value = pad_value

        self.ratio: float = 1.0
        self.pad_x: int = 0
        self.pad_y: int = 0
        self.blob: np.ndarray = self._prepare_blob()

    def _prepare_blob(self) -> np.ndarray:
        """Масштабирование с сохранением пропорций (letterbox) и перевод в 4D-тензор NCHW."""
        self.ratio = min(self.target_w / self.orig_w, self.target_h / self.orig_h)
        new_w = max(1, int(round(self.orig_w * self.ratio)))
        new_h = max(1, int(round(self.orig_h * self.ratio)))

        resized = cv2.resize(self.original_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.target_h, self.target_w, 3), self.pad_value, dtype=np.uint8)
        if self.center_pad:
            self.pad_x = (self.target_w - new_w) // 2
            self.pad_y = (self.target_h - new_h) // 2
        else:
            self.pad_x = 0
            self.pad_y = 0

        canvas[self.pad_y : self.pad_y + new_h, self.pad_x : self.pad_x + new_w] = resized

        return cv2.dnn.blobFromImage(
            canvas,
            scalefactor=self.scale_factor,
            size=(self.target_w, self.target_h),
            mean=(0, 0, 0),
            swapRB=self.swap_rb,
            crop=False,
        )

    def to_original_coords(self, boxes_xywh: np.ndarray) -> np.ndarray:
        """
        Перевод координат из пространства входа сети (cx, cy, w, h)
        в координаты исходного кадра (x1, y1, x2, y2).
        """
        if boxes_xywh.size == 0:
            return np.empty((0, 4), dtype=np.float32)

        cx = (boxes_xywh[:, 0] - self.pad_x) / self.ratio
        cy = (boxes_xywh[:, 1] - self.pad_y) / self.ratio
        bw = boxes_xywh[:, 2] / self.ratio
        bh = boxes_xywh[:, 3] / self.ratio

        x1 = np.clip(cx - bw / 2.0, 0, self.orig_w)
        y1 = np.clip(cy - bh / 2.0, 0, self.orig_h)
        x2 = np.clip(cx + bw / 2.0, 0, self.orig_w)
        y2 = np.clip(cy + bh / 2.0, 0, self.orig_h)
        return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


class FrameReader(ABC):
    """Абстрактный класс пакетного чтения кадров из видео или директории."""

    def __init__(self, batch_size: int = 8) -> None:
        if batch_size < 1:
            raise ValueError("Размер пачки (batch_size) должен быть >= 1")
        self.batch_size = batch_size
        self.fps: float = 25.0

    @staticmethod
    def create(source_path: str | Path, batch_size: int = 8) -> "FrameReader":
        path = Path(source_path)
        if path.is_dir():
            return DirectoryFrameReader(path, batch_size=batch_size)
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameReader(path, batch_size=batch_size)
        raise ValueError(f"Источник не является папкой с изображениями или видеофайлом: {path}")

    @abstractmethod
    def __iter__(self) -> Iterator[List[Tuple[int, np.ndarray]]]:
        """Генератор пачек кадров вида [(frame_id, frame), ...]."""

    @abstractmethod
    def release(self) -> None:
        """Освобождение ресурсов."""


class DirectoryFrameReader(FrameReader):
    """Чтение последовательности изображений из директории пачками."""

    def __init__(self, directory_path: str | Path, batch_size: int = 8) -> None:
        super().__init__(batch_size=batch_size)
        self.directory = Path(directory_path)
        files = [
            p for p in self.directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not files:
            raise ValueError(f"В директории нет изображений: {self.directory}")

        all_numeric = all(p.stem.isdigit() for p in files)
        self.files = sorted(files, key=lambda p: int(p.stem) if all_numeric else p.name)
        self.all_numeric = all_numeric

    def __iter__(self) -> Iterator[List[Tuple[int, np.ndarray]]]:
        batch: List[Tuple[int, np.ndarray]] = []
        for idx, img_path in enumerate(self.files):
            frame_id = int(img_path.stem) if self.all_numeric else idx
            frame = read_image(img_path)
            batch.append((frame_id, frame))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def release(self) -> None:
        pass


class VideoFrameReader(FrameReader):
    """Чтение кадров из видеофайла пачками."""

    def __init__(self, video_path: str | Path, batch_size: int = 8) -> None:
        super().__init__(batch_size=batch_size)
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise IOError(f"Не удалось открыть видеофайл: {self.video_path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 25.0

    def __iter__(self) -> Iterator[List[Tuple[int, np.ndarray]]]:
        frame_id = 0
        batch: List[Tuple[int, np.ndarray]] = []
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            batch.append((frame_id, frame))
            frame_id += 1
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def release(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


class FrameWriter(ABC):
    """Абстрактный класс записи обработанных кадров."""

    @staticmethod
    def create(output_path: str | Path, fps: float = 25.0) -> "FrameWriter":
        path = Path(output_path)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameWriter(path, fps=fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        """Запись одного кадра."""

    def write_batch(self, batch: List[Tuple[int, np.ndarray]]) -> None:
        """Пакетная запись пачки кадров."""
        for frame_id, frame in batch:
            self.write_frame(frame_id, frame)

    def write_all(self, batches: Iterator[List[Tuple[int, np.ndarray]]]) -> None:
        """Запись всех пачек из итератора."""
        for batch in batches:
            self.write_batch(batch)

    @abstractmethod
    def release(self) -> None:
        """Освобождение ресурсов."""


class DirectoryFrameWriter(FrameWriter):
    """Сохранение кадров в директорию как отдельных JPEG-файлов."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        out_file = self.output_dir / f"{frame_id:06d}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise IOError(f"Ошибка кодирования кадра {frame_id} в JPEG")
        encoded.tofile(str(out_file))

    def release(self) -> None:
        pass


class VideoFrameWriter(FrameWriter):
    """Сохранение последовательности кадров в видеофайл (.mp4 / .avi)."""

    def __init__(self, output_video: str | Path, fps: float = 25.0) -> None:
        self.output_video = Path(output_video)
        self.output_video.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer: Optional[cv2.VideoWriter] = None
        self.frame_size: Optional[Tuple[int, int]] = None

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.writer is None:
            self.frame_size = (w, h)
            fourcc_str = "MJPG" if self.output_video.suffix.lower() == ".avi" else "mp4v"
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            self.writer = cv2.VideoWriter(str(self.output_video), fourcc, self.fps, self.frame_size)
            if not self.writer.isOpened():
                raise IOError(f"Не удалось создать видеофайл: {self.output_video}")
        elif (w, h) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None