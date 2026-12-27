import logging
import os
from abc import ABC, abstractmethod
from collections import namedtuple

import cv2
import numpy as np

from data import Image

logger = logging.getLogger(__name__)

#box: (x1, y1, x2, y2) в пикселях исходного кадра
Detection = namedtuple('Detection', ['class_id', 'confidence', 'box'])


class ModelWrapper(ABC):
    """Обертка над ONNX-моделью детектирования.
    Параметры предобработки задаются атрибутами класса, декодирование выхода - методом decode."""
    name = None
    input_size = 640 #сторона квадратного входа сети
    scalefactor = 1 / 255 #множитель значений пикселей
    swap_rb = True #перестановка каналов BGR -> RGB
    center = True #поля letterbox с двух сторон

    def __init__(self, weights, num_classes, conf_threshold=0.4, nms_threshold=0.45):
        if not os.path.isfile(weights):
            raise FileNotFoundError(f'Файл модели не найден: {weights}')
        if not 0 < conf_threshold < 1 or not 0 < nms_threshold < 1: #уверенность и дубликат
            raise ValueError('Пороги достоверности и NMS должны быть в интервале (0, 1)')
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        self.num_classes = num_classes #число имен в файле классов
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.image = None
        logger.info('Модель %s загружена из %s', self.name, weights)

    @staticmethod
    def create(name, weights, num_classes, **params):
        """Фабрика оберток по имени модели."""
        if name not in MODELS:
            raise ValueError(f'Неизвестная модель: {name}. Доступны: {", ".join(MODELS)}')
        return MODELS[name](weights, num_classes, **params)

    def set_input(self, image):
        """Предобработка кадра и подача тензора на вход сети."""
        self.image = Image(image)
        self.net.setInput(self.image.to_tensor(self.input_size, self.scalefactor, self.swap_rb, self.center))

    def inference(self):
        """Прямой проход сети."""
        return self.net.forward()

    @abstractmethod
    def decode(self, output):
        """Выход сети -> прямоугольники (cx, cy, w, h) в координатах входа сети и матрица N x C
        достоверностей классов."""

    def process_output(self, output):
        """Декодирование предсказаний, выбор класса с наибольшей достоверностью, отсечение по порогу,
        перевод координат в исходный кадр и подавление не-максимумов отдельно для каждого класса."""
        boxes, class_scores = self.decode(output)
        if class_scores.shape[1] != self.num_classes:
            raise ValueError(f'Число классов модели ({class_scores.shape[1]}) не совпадает '
                             f'с числом имен в файле классов ({self.num_classes})')
        class_ids = class_scores.argmax(axis=1) #самый вероятный класс
        scores = class_scores.max(axis=1) #достоверность класса
        keep = scores >= self.conf_threshold
        if not keep.any():
            return []
        boxes = self.image.to_original(boxes[keep]) #переводим найденные прямоугольники в координаты исходного кадра
        scores, class_ids = scores[keep], class_ids[keep]

        xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]) #NMS принимает (x, y, w, h)
        indices = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), class_ids.tolist(),
                                          self.conf_threshold, self.nms_threshold) #удаление дубликатов одного объекта. Возвращает массив оставшихся прямоугольников
        return [Detection(int(class_ids[i]), float(scores[i]), tuple(int(round(v)) for v in boxes[i]))
                for i in np.array(indices).flatten()] #номер класса + уверенность + координаты прямоугольника

    def detect(self, image):
        """Полный цикл детектирования на одном кадре."""
        self.set_input(image)
        return self.process_output(self.inference())


class YoloV5Wrapper(ModelWrapper):
    """YOLOv5s (Ultralytics, релиз v7.0). Выход 1 x 25200 x 85: для каждого прямоугольника
    cx, cy, w, h, objectness и 80 вероятностей классов COCO."""
    name = 'yolov5'

    def decode(self, output):
        output = output[0]
        return output[:, :4], output[:, 5:] * output[:, 4:5] #достоверность = objectness * P(класс). objectness: насколько вероятно, что здесь вообще объект


class YoloV8Wrapper(ModelWrapper):
    """YOLOv8s (Ultralytics, экспорт в ONNX). Выход 1 x 84 x 8400: cx, cy, w, h и 80 достоверностей классов,
    отдельного objectness нет."""
    name = 'yolov8'

    def decode(self, output):
        output = output[0].T #84 x 8400 -> 8400 x 84
        return output[:, :4], output[:, 4:]


class YoloXWrapper(ModelWrapper):
    """YOLOX-s (Megvii). Вход - BGR без нормализации, поля letterbox только справа и снизу.
    Выход 1 x 8400 x 85 не декодирован: смещения центра относительно ячейки сетки, логарифмы размеров,
    objectness и 80 вероятностей классов. Ячейки идут по уровням с шагами 8, 16, 32."""
    name = 'yolox'
    scalefactor = 1.0
    swap_rb = False
    center = False
    STRIDES = (8, 16, 32)

    def __init__(self, weights, num_classes, conf_threshold=0.4, nms_threshold=0.45):
        super().__init__(weights, num_classes, conf_threshold, nms_threshold)
        grids, strides = [], [] #сетки и шаги
        for stride in self.STRIDES:
            size = self.input_size // stride
            xs, ys = np.meshgrid(np.arange(size), np.arange(size)) 
            grids.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
            strides.append(np.full((size * size, 1), stride))
        self.grid = np.vstack(grids).astype(np.float32)
        self.strides = np.vstack(strides).astype(np.float32)

    def decode(self, output):
        output = output[0]
        xy = (output[:, :2] + self.grid) * self.strides
        wh = np.exp(output[:, 2:4]) * self.strides
        return np.hstack([xy, wh]), output[:, 5:] * output[:, 4:5]


MODELS = {cls.name: cls for cls in (YoloV5Wrapper, YoloV8Wrapper, YoloXWrapper)}
