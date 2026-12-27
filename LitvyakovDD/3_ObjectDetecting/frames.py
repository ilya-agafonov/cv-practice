"""Чтение и запись последовательностей. В памяти только небольшая пачка кадров."""

from dataclasses import dataclass
from itertools import islice

import cv2
import numpy as np


IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_CODECS = {".avi": "MJPG", ".mp4": "mp4v"}


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Файл пуст — {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return image


@dataclass
class Frame:
    number: int
    name: str
    image: np.ndarray


class FrameReader:
    fps = 25.0  # при сборке видео из папки

    @staticmethod
    def create(path, validate=False):
        if path.is_dir() or path.suffix.lower() in IMAGES:
            return DirectoryFrameReader(path, validate)
        return VideoFrameReader(path)

    def batches(self, limit=None, size=8):
        if size < 1:
            raise ValueError("Размер пачки должен быть положительным")
        frames = islice(self, limit)
        while True:
            batch = list(islice(frames, size))
            if not batch:
                return
            yield batch

    def release(self):
        pass


class DirectoryFrameReader(FrameReader):
    def __init__(self, path, validate):
        if path.is_file():
            self.paths = [path]
            return
        paths = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGES]
        if not paths:
            raise ValueError(f"В папке {path} нет изображений")
        if all(p.stem.isdecimal() for p in paths):
            paths.sort(key=lambda p: int(p.stem))
            if validate and len({int(p.stem) for p in paths}) != len(paths):
                raise ValueError("Повторяются номера кадров в папке")
        elif validate:
            raise ValueError("Для валидации имена файлов должны быть номерами кадров")
        else:
            paths.sort()
        self.paths = paths

    def check_sequence(self, expected_count):
        numbers = [int(path.stem) for path in self.paths]
        if numbers != list(range(expected_count)):
            raise ValueError(f"Для полной проверки нужны все {expected_count} кадров по порядку")

    def __iter__(self):
        for index, path in enumerate(self.paths):
            number = index
            if path.stem.isdecimal():
                number = int(path.stem)
            yield Frame(number, path.name, read_image(path))


class VideoFrameReader(FrameReader):
    def __init__(self, path):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            self.release()
            raise ValueError(f"Не удалось открыть видео {path}")
        fps = self.video.get(cv2.CAP_PROP_FPS)
        if fps > 0 and np.isfinite(fps):
            self.fps = fps

    def __iter__(self):
        index = 0
        while True:
            ok, image = self.video.read()
            if not ok:
                if index == 0:
                    raise ValueError("В видео нет доступных кадров")
                return
            yield Frame(index, f"{index:06}.jpg", image)
            index += 1

    def release(self):
        self.video.release()


class FrameWriter:
    @staticmethod
    def create(path, fps=25.0):
        if not path.is_dir() and path.suffix.lower() in VIDEO_CODECS:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    def write_batch(self, batch):
        for frame in batch:
            self.write(frame)

    def write_all(self, batches):
        for batch in batches:
            self.write_batch(batch)

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, frame):
        path = self.folder / frame.name
        ok, data = cv2.imencode(path.suffix.lower(), frame.image)
        if not ok:
            raise OSError(f"Не удалось записать {path}")
        data.tofile(path)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.video = None

    def write(self, frame):
        size = frame.image.shape[1::-1]
        if self.video is None:
            if any(side % 2 for side in size):
                raise ValueError("Для записи видео нужны чётные ширина и высота кадра")
            self.size = size
            self.path.parent.mkdir(parents=True, exist_ok=True)
            codec = cv2.VideoWriter_fourcc(*VIDEO_CODECS[self.path.suffix.lower()])
            self.video = cv2.VideoWriter(str(self.path), codec, self.fps, size)
            if not self.video.isOpened():
                raise OSError(f"Не удалось открыть видео для записи {self.path}")
        if size != self.size:
            raise ValueError("При записи видео все кадры должны быть одного размера")
        self.video.write(frame.image)

    def release(self):
        if self.video is not None:
            self.video.release()
