#Чтение и подготовка изобр, чтение и запись послед-стей
from abc import ABC, abstractmethod
from itertools import islice

import cv2
import numpy as np


IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path):
    #Функция read_image получает путь к изображению и возвращает массив его пикселей.
    data = np.fromfile(path, dtype=np.uint8) #читает содержимое файла в массив байтов
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None #декодирует эти байты в цветное изображение
    if frame is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return frame


def read_classnames(path):
    names = [s.strip().lower() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(names) != 80 or names.count("car") != 1:
        raise ValueError("Ожидаются 80 имён COCO, включая car, в порядке выходов сети")
    return names


class Image: #предварительная обработка кадра
    def __init__(self, frame, size, centered):
        self.height, self.width = frame.shape[:2]
        w, h = size
        scale = min(w / self.width, h / self.height)
        rounding = round if centered else int
        rw = max(1, rounding(self.width * scale))
        rh = max(1, rounding(self.height * scale))
        self.scale = np.array([rw / self.width, rh / self.height])
        self.offset = np.array([(w-rw)//2, (h-rh)//2] if centered else [0, 0])
        x, y = self.offset
        padded = np.full((h, w, 3), 114, dtype=np.uint8)
        padded[y:y+rh, x:x+rw] = cv2.resize(frame, (rw, rh))
        self.blob = cv2.dnn.blobFromImage(padded, 1/255 if centered else 1, swapRB=True)

    def corners(self, xywh):
        center = (xywh[:, :2] - self.offset) / self.scale
        half = xywh[:, 2:] / (2 * self.scale)
        lo = np.clip(center - half, 0, [self.width, self.height])
        hi = np.clip(center + half, 0, [self.width, self.height])
        return np.column_stack((lo, hi))


class FrameReader(ABC): #общ интерф чтения кадров
    fps = 25.0

    @staticmethod
    def create(path, validation):
        if path.is_dir():
            return DirectoryFrameReader(path, validation) #для папки
        return VideoFrameReader(path) #для видео

    @abstractmethod
    def frames(self, step):
        pass

    def batches(self, size, step):
        selected = self.frames(step)
        while batch := list(islice(selected, size)):
            yield batch

    def release(self):
        pass


class DirectoryFrameReader(FrameReader):  #находит изобр и сорт их
    def __init__(self, path, validation):
        files = [p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES and p.is_file()]
        if not files:
            raise ValueError(f"В папке нет изображений: {path}")
        numeric = all(p.stem.isdecimal() for p in files)
        if validation and not numeric:
            raise ValueError("Для валидации имена кадров должны содержать числовой ID")
        self.files = sorted(files, key=lambda p: int(p.stem) if numeric else p.name)
        self.ids = [int(p.stem) for p in self.files] if numeric else range(len(files))
        if len(set(self.ids)) != len(files):
            raise ValueError("Номера кадров повторяются")

    def frames(self, step): #выдает № изобр с учетом шага
        for frame_id, path in islice(zip(self.ids, self.files), 0, None, step):
            yield frame_id, read_image(path)


class VideoFrameReader(FrameReader):
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path)) #откр и получ част кадров
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видео {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def frames(self, step): #послед-но читает
        frame_id = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if frame_id == 0:
                    raise ValueError("В видео нет доступных кадров")
                return
            if frame_id % step == 0:
                yield frame_id, frame
            frame_id += 1

    def release(self):
        self.cap.release()


class FrameWriter(ABC): #общ интерф записи
    @staticmethod
    def create(path, fps): #выб видео или папку изобр
        if path.suffix.lower() in {".avi", ".mp4"}:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, frame_id, frame):
        pass

    def write_batch(self, batch):
        for frame_id, frame in batch:
            self.write(frame_id, frame)

    def write_all(self, batches):
        for batch in batches:
            self.write_batch(batch)

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter): #сохр кадры с номером в имени
    def __init__(self, path):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, frame_id, frame):
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise OSError("Ошибка кодирования JPEG")
        data.tofile(self.path / f"{frame_id:06d}.jpg")


class VideoFrameWriter(FrameWriter):#созд-т видео при записи первого кадра
    def __init__(self, path, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self.writer = None

    def write(self, frame_id, frame):
        size = (frame.shape[1], frame.shape[0])
        if self.writer is None:
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.size = size #разм-ры всех кадров совп
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Ошибка создания видео {self.path}")
        if size != self.size:
            raise ValueError("Для записи видео кадры должны быть одного размера")
        self.writer.write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()
