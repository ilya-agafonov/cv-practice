import os
from abc import ABC, abstractmethod

import cv2
import numpy as np

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')
DEFAULT_FPS = 25 


def read_image(path):
    """Читает цветное изображение"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Файл не найден: {path}')
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Не удалось прочитать изображение: {path}')
    return image


def save_image(path, image):
    """Сохраняет изображение, формат определяется по расширению файла."""
    ok, buffer = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise ValueError(f'Не удалось сохранить изображение: {path}')
    buffer.tofile(path)


def read_classnames(path):
    """Имена классов из текстового файла, по одному в строке. Номер класса = номер строки (с нуля)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Файл классов не найден: {path}')
    with open(path, encoding='utf-8') as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f'Файл классов пуст: {path}')
    return names


class Image:
    """Кадр и его предобработка для сети: letterbox до квадрата и четырехмерный тензор 1 x 3 x size x size.
    Запоминает масштаб и отступы, чтобы вернуть прямоугольники в координаты исходного кадра."""
    PAD_COLOR = 114 #серый цвет полей, как при обучении YOLO

    def __init__(self, data):
        self.data = data
        self.height, self.width = data.shape[:2]
        self.scale = 1.0
        self.pad = (0, 0)

    def to_tensor(self, size, scalefactor=1 / 255, swap_rb=True, center=True):
        """Уменьшение с сохранением пропорций, дополнение до квадрата size x size серыми полями, 
        нормализация умножением на scalefactor, при swap_rb перестановка каналов BGR -> RGB, раскладка HWC -> 1 x C x H x W."""
        self.scale = min(size / self.width, size / self.height)
        new_w = max(1, round(self.width * self.scale)) 
        new_h = max(1, round(self.height * self.scale))
        left = (size - new_w) // 2 if center else 0
        top = (size - new_h) // 2 if center else 0
        self.pad = (left, top)

        canvas = np.full((size, size, 3), self.PAD_COLOR, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = cv2.resize(self.data, (new_w, new_h),interpolation=cv2.INTER_LINEAR)
        return cv2.dnn.blobFromImage(canvas, scalefactor=scalefactor, swapRB=swap_rb)

    def to_original(self, boxes):
        """Переводит прямоугольники (cx, cy, w, h) из координат входа сети в (x1, y1, x2, y2) исходного кадра."""
        left, top = self.pad
        x1 = (boxes[:, 0] - boxes[:, 2] / 2 - left) / self.scale #левый край
        y1 = (boxes[:, 1] - boxes[:, 3] / 2 - top) / self.scale
        x2 = (boxes[:, 0] + boxes[:, 2] / 2 - left) / self.scale #правый край
        y2 = (boxes[:, 1] + boxes[:, 3] / 2 - top) / self.scale
        result = np.stack([x1, y1, x2, y2], axis=1)
        result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, self.width) #прямоугольник не выходит за границы кадра
        result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, self.height)
        return result


class FrameReader(ABC):
    """Чтение последовательности кадров небольшими пачками. Кадр - пара (имя, изображение BGR)."""
    fps = DEFAULT_FPS

    def __init__(self, source, batch_size=16):
        if batch_size <= 0:
            raise ValueError('Размер пачки должен быть положительным')
        self.source = source
        self.batch_size = batch_size

    @staticmethod
    def create(source, batch_size=16):
        """Директория -> DirectoryFrameReader, файл -> VideoFrameReader."""
        if os.path.isdir(source):
            return DirectoryFrameReader(source, batch_size)
        if os.path.isfile(source):
            return VideoFrameReader(source, batch_size)
        raise FileNotFoundError(f'Нет такого видео или директории: {source}')

    @abstractmethod
    def read_frame(self):
        """Следующий кадр (имя, изображение) или None, если кадры закончились."""

    def read_batch(self):
        """Пачка из не более чем batch_size кадров, пустой список в конце последовательности."""
        batch = []
        while len(batch) < self.batch_size:
            frame = self.read_frame()
            if frame is None:
                break
            batch.append(frame)
        return batch

    def __iter__(self):
        while batch := self.read_batch():
            yield batch

    #Освобождение ресурсов
    def release(self):
        pass


class VideoFrameReader(FrameReader):
    """Кадры видеофайла. Имя кадра - его номер в видео."""

    def __init__(self, source, batch_size=16):
        super().__init__(source, batch_size)
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise ValueError(f'Не удалось открыть видео: {source}')
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        self.index = 0 #номер следующего кадра

    def read_frame(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        name = f'{self.index:06d}' #имя по номеру: 0 -> '000000', 42 -> '000042'
        self.index += 1
        return name, frame

    def release(self):
        self.capture.release()


class DirectoryFrameReader(FrameReader):
    """Изображения директории в порядке сортировки имен файлов. Имя кадра - имя файла без расширения."""

    def __init__(self, source, batch_size=16):
        super().__init__(source, batch_size)
        self.paths = sorted(os.path.join(source, name) for name in os.listdir(source)
                            if name.lower().endswith(IMAGE_EXTENSIONS))
        if not self.paths:
            raise ValueError(f'В директории нет изображений: {source}')
        self.index = 0

    def read_frame(self):
        if self.index >= len(self.paths):
            return None
        path = self.paths[self.index]
        self.index += 1
        return os.path.splitext(os.path.basename(path))[0], read_image(path)


class FrameWriter(ABC):
    """Запись кадров с отрисованными прямоугольниками."""

    @staticmethod
    def create(path, fps=DEFAULT_FPS):
        """Путь с расширением видео -> VideoFrameWriter, иначе путь считается директорией -> DirectoryFrameWriter."""
        if path.lower().endswith(VIDEO_EXTENSIONS):
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, name, frame):
        """Записывает один кадр."""

    def write_batch(self, batch):
        """Записывает пачку кадров (имя, изображение)."""
        for name, frame in batch:
            self.write(name, frame)

    def write_all(self, frames):
        """Записывает все кадры и освобождает ресурсы."""
        self.write_batch(frames)
        self.release()

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    """Каждый кадр сохраняется отдельным файлом <имя>.jpg."""

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder

    def write(self, name, frame):
        save_image(os.path.join(self.folder, f'{name}.jpg'), frame)


class VideoFrameWriter(FrameWriter):
    """Запись кадров в видеофайл (кодек MPEG-4). Размер видео берется из первого записанного кадра."""

    def __init__(self, path, fps=DEFAULT_FPS):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        self.path = path
        self.fps = fps
        self.size = None
        self.writer = None

    def write(self, name, frame):
        if self.writer is None:
            self.size = (frame.shape[1], frame.shape[0])
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, self.size)
            if not self.writer.isOpened():
                raise ValueError(f'Не удалось создать видеофайл: {self.path}')
        if (frame.shape[1], frame.shape[0]) != self.size: #кадр другого размера VideoWriter молча пропускает
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()
