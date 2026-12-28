"""
Классы записи результатов детектирования: сохранение кадров как отдельных
изображений (DirectoryFrameWriter) или запись в видеофайл (VideoFrameWriter).
"""
import os
from abc import ABC, abstractmethod

import cv2


class FrameWriter(ABC):
    """Базовый класс записи кадров результата.

    Поддерживает пакетную запись (write_batch, write_all) и освобождение
    ресурсов (release), может использоваться как контекстный менеджер.
    """

    def __init__(self, destination):
        self.destination = destination

    @classmethod
    def create(cls, destination, fps=None, frame_size=None, default_extension=".png"):
        """Фабричный метод: выбирает подходящий наследник по расширению/типу пути.

        Файлы .mp4/.avi/.mov/.mkv -> VideoFrameWriter, иначе -> DirectoryFrameWriter.
        """
        return create_frame_writer(destination, fps, frame_size, default_extension)

    def open(self):
        """Подготавливает writer к записи (создание директории/видеопотока)."""

    @abstractmethod
    def write(self, frame_index, frame):
        """Записывает один кадр."""

    def write_batch(self, frames):
        """Записывает пачку кадров [(frame_index, frame), ...]."""
        for frame_index, frame in frames:
            self.write(frame_index, frame)

    def write_all(self, frames):
        """Записывает произвольное количество кадров из итератора."""
        for frame_index, frame in frames:
            self.write(frame_index, frame)

    @abstractmethod
    def release(self):
        """Завершает запись и освобождает ресурсы."""

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


class DirectoryFrameWriter(FrameWriter):
    """Сохранение кадров в директорию как отдельных изображений."""

    def __init__(self, directory, extension=".png", name_pattern="frame_%06d%s"):
        super().__init__(directory)
        self.extension = extension if extension.startswith(".") else "." + extension
        self.name_pattern = name_pattern
        self.written_count = 0

    def open(self):
        os.makedirs(self.destination, exist_ok=True)

    def write(self, frame_index, frame):
        filename = os.path.join(self.destination, self.name_pattern % (frame_index, self.extension))
        ok = cv2.imwrite(filename, frame)
        if not ok:
            raise IOError("Не удалось записать кадр: %s" % filename)
        self.written_count += 1

    def release(self):
        # для директории ресурсов не остаётся
        pass


class VideoFrameWriter(FrameWriter):
    """Запись кадров в видеофайл средствами cv2.VideoWriter."""

    FOURCC_BY_EXTENSION = {
        ".mp4": "mp4v",
        ".mov": "mp4v",
        ".avi": "XVID",
        ".mkv": "mp4v",
    }

    def __init__(self, video_path, fps=25.0, frame_size=(1280, 720)):
        super().__init__(video_path)
        self.fps = fps if fps and fps > 0 else 25.0
        self.frame_size = frame_size
        self.writer = None
        self.written_count = 0

    def open(self):
        if self.writer is not None:
            return
        parent = os.path.dirname(os.path.abspath(self.destination))
        os.makedirs(parent, exist_ok=True)
        extension = os.path.splitext(self.destination)[1].lower()
        fourcc_name = self.FOURCC_BY_EXTENSION.get(extension, "mp4v")
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        self.writer = cv2.VideoWriter(self.destination, fourcc, self.fps, self.frame_size)
        if not self.writer.isOpened():
            raise IOError("Не удалось открыть видеопоток для записи: %s" % self.destination)

    def write(self, frame_index, frame):
        if self.writer is None:
            self.open()
        h, w = frame.shape[:2]
        if (w, h) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)
        self.writer.write(frame)
        self.written_count += 1

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def create_frame_writer(destination, fps=None, frame_size=None, default_extension=".png"):
    """Фабрика: выбирает подходящий FrameWriter по расширению пути.

    Файлы .mp4/.avi/.mov/.mkv записываются как видео (VideoFrameWriter),
    остальные пути трактуются как директория (DirectoryFrameWriter).
    """
    if destination is None:
        return None
    extension = os.path.splitext(destination)[1].lower()
    if extension in VideoFrameWriter.FOURCC_BY_EXTENSION:
        if fps is None or frame_size is None:
            raise ValueError("Для записи видео требуются fps и frame_size")
        return VideoFrameWriter(destination, fps, frame_size)
    return DirectoryFrameWriter(destination, default_extension)
