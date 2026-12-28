
from abc import ABC, abstractmethod
import os

import cv2

from image_utils import IMAGE_EXTENSIONS, read_image, to_system_path

# Поддерживаемые расширения видеофайлов
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def _extract_frame_id(file_path, fallback_index):
    """Извлекает целочисленный номер кадра из имени файла или возвращает индекс."""
    base_name = os.path.basename(file_path)
    stem = os.path.splitext(base_name)[0]
    if stem.isdigit():
        return int(stem)
    return fallback_index


def _is_video_path(path):
    extension = os.path.splitext(path)[1].lower()
    return extension in VIDEO_EXTENSIONS


# ---------------------------------------------------------------------------
# Чтение кадров (FrameReader)
# ---------------------------------------------------------------------------

class FrameReader(ABC):
    """Абстрактный класс для пакетного чтения кадров."""

    def __init__(self, batch_size=16, max_frames=None):
        if batch_size < 1:
            raise ValueError("Размер пачки batch_size должен быть >= 1")
        if max_frames is not None and max_frames < 1:
            raise ValueError("Ограничение max_frames должно быть >= 1")
        self.batch_size = int(batch_size)
        self.max_frames = max_frames
        self._frames_read = 0

    @staticmethod
    def create(source, batch_size=16, max_frames=None):
        """Фабричный метод выбора реализации по типу источника."""
        system_source = to_system_path(source)
        if os.path.isdir(system_source):
            return DirectoryFrameReader(source, batch_size=batch_size, max_frames=max_frames)
        if os.path.isfile(system_source):
            if _is_video_path(source):
                return VideoFrameReader(source, batch_size=batch_size, max_frames=max_frames)
            raise ValueError(f"Неподдерживаемый формат видеофайла: {source}")
        raise FileNotFoundError(f"Источник кадров не найден: {source}")

    @property
    @abstractmethod
    def fps(self):
        pass

    @property
    @abstractmethod
    def frame_size(self):
        pass

    @abstractmethod
    def read_batch(self):
        """Возвращает список пар (frame_id, bgr_image) размером до batch_size."""
        pass

    def iter_batches(self):
        """Последовательно выдает непустые пачки кадров."""
        while True:
            batch = self.read_batch()
            if len(batch) == 0:
                break
            yield batch

    @abstractmethod
    def release(self):
        pass


class DirectoryFrameReader(FrameReader):
    """Чтение кадров из директории с изображениями."""

    def __init__(self, directory, batch_size=16, max_frames=None):
        super().__init__(batch_size=batch_size, max_frames=max_frames)
        system_dir = to_system_path(directory)
        if not os.path.isdir(system_dir):
            raise FileNotFoundError(f"Директория с кадрами не найдена: {directory}")

        self.directory = directory
        self._paths = []
        for file_name in sorted(os.listdir(system_dir)):
            full_path = os.path.join(directory, file_name)
            ext = os.path.splitext(file_name)[1].lower()
            if os.path.isfile(to_system_path(full_path)) and ext in IMAGE_EXTENSIONS:
                self._paths.append(full_path)

        if len(self._paths) == 0:
            raise ValueError(f"В директории {directory} не найдено изображений")

        first_image = read_image(self._paths[0])
        self._frame_size = (int(first_image.shape[1]), int(first_image.shape[0]))
        self._cursor = 0

    @property
    def fps(self):
        return 25.0

    @property
    def frame_size(self):
        return self._frame_size

    def read_batch(self):
        batch = []
        while len(batch) < self.batch_size and self._cursor < len(self._paths):
            if self.max_frames is not None and self._frames_read >= self.max_frames:
                break
            path = self._paths[self._cursor]
            frame_id = _extract_frame_id(path, self._cursor)
            image = read_image(path)
            batch.append((frame_id, image))
            self._cursor += 1
            self._frames_read += 1
        return batch

    def release(self):
        pass


class VideoFrameReader(FrameReader):
    """Чтение кадров из видеофайла через cv2.VideoCapture."""

    def __init__(self, video_path, batch_size=16, max_frames=None):
        super().__init__(batch_size=batch_size, max_frames=max_frames)
        if not os.path.isfile(to_system_path(video_path)):
            raise FileNotFoundError(f"Видеофайл не найден: {video_path}")

        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл: {video_path}")

        raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self._fps = raw_fps if raw_fps > 0.0 else 25.0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame_size = (width, height)

    @property
    def fps(self):
        return self._fps

    @property
    def frame_size(self):
        return self._frame_size

    def read_batch(self):
        batch = []
        while len(batch) < self.batch_size:
            if self.max_frames is not None and self._frames_read >= self.max_frames:
                break
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            batch.append((self._frames_read, frame))
            self._frames_read += 1
        return batch

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ---------------------------------------------------------------------------
# Запись кадров (FrameWriter)
# ---------------------------------------------------------------------------

class FrameWriter(ABC):
    """Абстрактный класс для пакетной записи кадров."""

    @staticmethod
    def create(destination, fps=25.0, frame_size=None):
        """Фабричный метод выбора класса записи по расширению пути."""
        if _is_video_path(destination):
            return VideoFrameWriter(destination, fps=fps, frame_size=frame_size)
        return DirectoryFrameWriter(destination)

    @abstractmethod
    def write_batch(self, frames):
        pass

    def write_all(self, frames):
        """Записывает всю последовательность кадров."""
        self.write_batch(frames)

    @abstractmethod
    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    """Сохранение кадров как отдельных JPG-изображений в директории."""

    def __init__(self, directory):
        self.directory = directory
        os.makedirs(to_system_path(directory), exist_ok=True)
        self._counter = 0

    def write_batch(self, frames):
        for item in frames:
            if isinstance(item, tuple) and len(item) == 2:
                frame_id, image = item
            else:
                frame_id = self._counter
                image = item
            self._counter += 1

            out_path = os.path.join(self.directory, f"{int(frame_id):06d}.jpg")
            ok, encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise ValueError(f"Не удалось закодировать кадр для сохранения: {out_path}")
            encoded.tofile(to_system_path(out_path))

    def release(self):
        pass


class VideoFrameWriter(FrameWriter):
    """Запись кадров в видеофайл через cv2.VideoWriter."""

    def __init__(self, video_path, fps=25.0, frame_size=None):
        self.video_path = video_path
        self.fps = float(fps) if fps > 0.0 else 25.0
        self.frame_size = frame_size
        self._writer = None

        parent = os.path.dirname(os.path.abspath(video_path))
        if len(parent) > 0:
            os.makedirs(to_system_path(parent), exist_ok=True)

        if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
            self._init_writer(frame_size)

    def _init_writer(self, size):
        ext = os.path.splitext(self.video_path)[1].lower()
        codec = "XVID" if ext == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (int(size[0]), int(size[1])))
        if not self._writer.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл для записи: {self.video_path}")

    def write_batch(self, frames):
        for item in frames:
            if isinstance(item, tuple) and len(item) == 2:
                image = item[1]
            else:
                image = item

            if self._writer is None:
                h, w = image.shape[:2]
                self._init_writer((w, h))
            self._writer.write(image)

    def release(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
