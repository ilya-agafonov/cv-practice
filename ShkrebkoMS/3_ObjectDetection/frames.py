import re
from abc import ABC, abstractmethod
from itertools import islice

import cv2

from utils import read_image

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}


# Выбирает источник кадров и объединяет кадры в небольшие пачки.
class FrameReader(ABC):
    fps = 25.0

    # Для папки и видео используем разные способы чтения.
    @staticmethod
    def create(path, start=None):
        if path.is_dir():
            return DirectoryFrameReader(path, start)
        return VideoFrameReader(path, start)

    @abstractmethod
    def __iter__(self):
        """Выдаёт пары (номер кадра, изображение)."""

    # islice берёт до size кадров. Пустой список завершает цикл.
    def batches(self, size):
        stream = iter(self)
        while batch := list(islice(stream, size)):
            yield batch

    def release(self):
        pass


# Сортирует файлы по номерам кадров и читает изображения по запросу.
class DirectoryFrameReader(FrameReader):
    def __init__(self, path, start):
        files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGES]
        if not files:
            raise ValueError("В папке нет изображений")
        # Последнее число в имени: frame_0012.jpg -> 12.
        numbers = {p: re.search(r"(\d+)$", p.stem) for p in files}
        if all(numbers.values()):
            ids = {p: int(match.group()) for p, match in numbers.items()}
            files.sort(key=lambda p: (ids[p], p.name))
            # Сохраняем исходные номера, чтобы пропуск файла не сдвинул разметку.
            if start is None and len(set(ids.values())) == len(files):
                self.items = [(ids[p], p) for p in files]
                return
        else:
            files.sort()
        self.items = list(enumerate(files, start or 0))

    # Загружаем изображение только при запросе следующего кадра.
    def __iter__(self):
        for number, path in self.items:
            yield number, read_image(path)


# Читает видео по одному кадру и присваивает каждому кадру номер.
class VideoFrameReader(FrameReader):
    def __init__(self, path, start):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise ValueError(f"Не удалось открыть видео {path}")
        self.start = start or 0
        fps = self.video.get(cv2.CAP_PROP_FPS)
        if fps > 0:
            self.fps = fps

    def __iter__(self):
        number = self.start
        while True:
            ok, frame = self.video.read()
            if not ok:
                break
            yield number, frame
            number += 1

    def release(self):
        self.video.release()


# Выбирает способ сохранения и записывает кадры пачками.
class FrameWriter(ABC):
    # По расширению пути выбираем видеофайл или папку с изображениями.
    @staticmethod
    def create(path, fps):
        if path.suffix.lower() in VIDEOS and not path.is_dir():
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, number, frame):
        pass

    def write_batch(self, batch):
        for number, frame in batch:
            self.write(number, frame)

    # Записываем все пачки и закрываем файл даже при ошибке.
    def write_all(self, batches):
        try:
            for batch in batches:
                self.write_batch(batch)
        finally:
            self.release()

    def release(self):
        pass


# Сохраняет каждый кадр в отдельный JPEG-файл с номером кадра в имени.
class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, number, frame):
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Ошибка кодирования JPEG")
        data.tofile(self.path / f"{number:06d}.jpg")


# Объединяет кадры в видео с заданной частотой кадров.
class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self.video = None

    # Размер видео определяем по первому кадру.
    def write(self, number, frame):
        size = frame.shape[1], frame.shape[0]
        if self.video is None:
            self.size = size
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.video = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec),
                                         self.fps, size)
            if not self.video.isOpened():
                raise ValueError(f"Не удалось создать видео {self.path}")
        if size != self.size:
            raise ValueError("Для записи видео нужны кадры одинакового размера")
        self.video.write(frame)

    def release(self):
        if self.video is not None:
            self.video.release()
