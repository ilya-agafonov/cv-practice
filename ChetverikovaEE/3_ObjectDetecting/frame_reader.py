"""
Извлечение кадров из видеофайла или директории с изображениями.

Кадры извлекаются батчами.
"""
import os
from abc import ABC, abstractmethod

import cv2

from image_utils import read_image, natural_sort_key

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class FrameReader(ABC):
    """Базовый класс источника кадров.

    Поставка кадров ведётся батчами: метод read_batch() возвращает список
    пар (номер кадра, кадр BGR). Кадры нумеруются с нуля; для видеофайла
    номер кадра совпадает с его индексом в потоке, для директории - с
    позицией файла в отсортированном списке (естественный порядок).
    """

    def __init__(self, source, batch_size=8):
        if batch_size < 1:
            raise ValueError("batch_size должен быть >= 1")
        self.source = source
        self.batch_size = batch_size
        self._opened = False

    @abstractmethod
    def open(self):
        """Открывает источник данных."""

    @abstractmethod
    def read_batch(self):
        """Возвращает следующую пачку кадров [(index, frame), ...] или [] при конце."""

    @abstractmethod
    def close(self):
        """Освобождает ресурсы источника."""

    def __iter__(self):
        if not self._opened:
            self.open()
        return self

    def __next__(self):
        batch = self.read_batch()
        if not batch:
            self.close()
            raise StopIteration
        return batch

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @property
    def opened(self):
        return self._opened

    @classmethod
    def create(cls, source, batch_size=8):
        """Фабричный метод: выбирает наследника по типу пути (директория или файл)."""
        return create_frame_reader(source, batch_size)


class VideoFrameReader(FrameReader):
    """Чтение кадров из видеофайла средствами cv2.VideoCapture."""

    def __init__(self, video_path, batch_size=8):
        super().__init__(video_path, batch_size)
        self.capture = None
        self.fps = 0.0
        self.frame_size = None  # (width, height)
        self.total_frames = None

    def open(self):
        if self._opened:
            return
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            raise ValueError("Не удалось открыть видеофайл: %s" % self.source)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.frame_size = (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                           int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self._index = 0
        self._opened = True

    def read_batch(self):
        if not self._opened:
            self.open()
        batch = []
        while len(batch) < self.batch_size:
            ok, frame = self.capture.read()
            if not ok:
                break
            batch.append((self._index, frame))
            self._index += 1
        return batch

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self._opened = False


class DirectoryFrameReader(FrameReader):
    """Чтение кадров из директории с изображениями (последовательность кадров видео)."""

    def __init__(self, directory, batch_size=8, extensions=IMAGE_EXTENSIONS):
        super().__init__(directory, batch_size)
        self.extensions = tuple(e.lower() for e in extensions)
        self._files = []
        self._cursor = 0

    def open(self):
        if self._opened:
            return
        if not os.path.isdir(self.source):
            raise ValueError("Директория с кадрами не найдена: %s" % self.source)
        names = [name for name in os.listdir(self.source)
                 if name.lower().endswith(self.extensions)]
        if not names:
            raise ValueError("В директории нет изображений: %s" % self.source)
        # естественная сортировка: frame_2.png < frame_10.png
        self._files = sorted(names, key=natural_sort_key)
        self._cursor = 0
        self._opened = True

    @property
    def total_frames(self):
        return len(self._files)

    def read_batch(self):
        if not self._opened:
            self.open()
        batch = []
        while len(batch) < self.batch_size and self._cursor < len(self._files):
            name = self._files[self._cursor]
            frame = read_image(os.path.join(self.source, name))
            batch.append((self._cursor, frame))
            self._cursor += 1
        return batch

    def close(self):
        self._cursor = 0
        self._opened = False


def create_frame_reader(source, batch_size=8):
    """Фабрика: выбирает подходящий FrameReader по типу пути.

    Директория -> DirectoryFrameReader, файл -> VideoFrameReader.
    """
    if os.path.isdir(source):
        return DirectoryFrameReader(source, batch_size)
    if os.path.isfile(source):
        return VideoFrameReader(source, batch_size)
    raise ValueError("Источник данных не найден: %s" % source)
