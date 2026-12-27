from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from utils import Detection, Image


# Загружает ONNX-модель, запускает её и удаляет дублирующиеся рамки автомобилей.
class ModelWrapper(ABC):
    def __init__(self, weights, names, confidence, nms):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Нет весов {weights}. Укажите --weights или распакуйте папку models")
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        self.car = names.index("car")
        self.classes = len(names)
        self.confidence = confidence
        self.nms = nms

    # Передаём подготовленное изображение на вход сети.
    def set_input(self, image):
        self.net.setInput(image.blob())

    # Выполняем прямой проход и получаем выходной тензор.
    def inference(self):
        return self.net.forward()

    @abstractmethod
    def decode(self, output):
        """Вернуть координаты и оценки всех классов для каждой рамки."""

    # Фильтруем кандидатов, восстанавливаем координаты и удаляем дубли через NMS.
    def process_output(self, output, image):
        boxes, scores = self.decode(output)
        # Берём только те рамки, где автомобиль является лучшим классом.
        car_scores = scores[:, self.car]
        keep = (car_scores > self.confidence) & (scores.argmax(axis=1) == self.car)
        corners = image.restore(boxes[keep])
        car_scores = car_scores[keep]

        # Для NMS OpenCV ожидает верхний левый угол, ширину и высоту.
        rects = corners.copy()
        rects[:, 2:] -= rects[:, :2]
        valid = (rects[:, 2:] > 0).all(axis=1)
        if not valid.any():
            return []
        corners = corners[valid]
        car_scores = car_scores[valid]
        ids = cv2.dnn.NMSBoxes(rects[valid].tolist(), car_scores.tolist(),
                               self.confidence, self.nms)
        return [Detection(tuple(corners[i].tolist()), float(car_scores[i]))
                for i in np.asarray(ids).ravel()]

    # Обрабатываем один кадр от подготовки изображения до списка рамок.
    def detect(self, frame):
        image = Image(frame)
        self.set_input(image)
        return self.process_output(self.inference(), image)


# Умножает оценку каждого класса на вероятность наличия объекта в рамке.
class YOLOv5(ModelWrapper):
    def decode(self, output):
        if output.ndim != 3 or output.shape[2] != 5 + self.classes:
            raise ValueError(f"Ожидался выход YOLOv5 [1,N,5+C], получен {output.shape}")
        rows = output[0]
        objectness = rows[:, 4:5]
        return rows[:, :4], rows[:, 5:] * objectness


# Разбирает общий формат выхода YOLOv8 и YOLO11 с готовыми оценками классов.
class YOLOv8And11(ModelWrapper):
    def decode(self, output):
        if output.ndim != 3 or output.shape[1] != 4 + self.classes:
            raise ValueError(f"Ожидался выход [1,4+C,N], получен {output.shape}")
        # После транспонирования каждая строка описывает одну рамку.
        rows = output[0].T
        return rows[:, :4], rows[:, 4:]


# По имени модели выбираем класс с подходящим способом разбора выхода.
MODELS = {"yolov5s": YOLOv5, "yolov8s": YOLOv8And11, "yolo11s": YOLOv8And11}
