from abc import ABC, abstractmethod

import cv2
import numpy as np


INPUT_SIZE = (640, 480)
NMS_IOU = 0.45


def read_classnames(path):
    names = path.read_text(encoding="utf-8-sig").strip().lower().splitlines()
    names = [name.strip() for name in names]
    if len(names) != 80 or not all(names) or len(set(names)) != 80 or "car" not in names:
        raise ValueError("Нужны 80 разных имён классов в порядке модели, включая car")
    return names


class Image:
    """Исходный кадр и параметры его преобразования в координаты сети."""

    def __init__(self, frame):
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        target_w, target_h = INPUT_SIZE
        scale = min(target_w / self.width, target_h / self.height)
        self.resized_width = max(1, round(self.width * scale))
        self.resized_height = max(1, round(self.height * scale))
        self.left = (target_w - self.resized_width) // 2
        self.top = (target_h - self.resized_height) // 2

    def letterbox(self):
        target_w, target_h = INPUT_SIZE
        resized = self.frame
        size = (self.resized_width, self.resized_height)
        if size != (self.width, self.height):
            resized = cv2.resize(self.frame, size, interpolation=cv2.INTER_LINEAR)
        bottom = target_h - self.resized_height - self.top
        right = target_w - self.resized_width - self.left
        return cv2.copyMakeBorder(resized, self.top, bottom, self.left, right,
                                  cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def blob(self):
        padded = self.letterbox()
        return cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)

    def original_box(self, box):
        x, y, width, height = box

        x -= self.left
        y -= self.top
        scale_x = self.width / self.resized_width
        scale_y = self.height / self.resized_height

        x1 = max(0, x * scale_x)
        y1 = max(0, y * scale_y)
        x2 = min(self.width, (x + width) * scale_x)
        y2 = min(self.height, (y + height) * scale_y)
        if x2 > x1 and y2 > y1:
            return x1, y1, x2, y2
        return None 


class ModelWrapper(ABC):
    def __init__(self, weights):
        self.net = cv2.dnn.readNetFromONNX(str(weights))

    def set_input(self, image):
        self.net.setInput(image.blob())

    def inference(self):
        return self.net.forward()

    def detect(self, frame):
        image = Image(frame)
        self.set_input(image)
        output = self.inference()
        return self.process_output(output, image)

    @abstractmethod
    def process_output(self, output, image):
        """Вернуть пары (оценка, рамка) в координатах исходного кадра."""


class YOLO(ModelWrapper):
    def __init__(self, weights, classes, conf):
        self.car_id = read_classnames(classes).index("car")
        self.conf = conf
        super().__init__(weights)

    def process_output(self, output, image):
        if output.shape != (1, 84, 6300):
            raise ValueError(f"Ожидался выход (1, 84, 6300), получен {output.shape}")
        if not np.isfinite(output).all():
            raise ValueError("Сеть вернула NaN или бесконечность")

        # Каждая строка содержит центр, размеры рамки и 80 оценок классов.

        #было (1, 84, 6300)
        rows = output[0].T
        # стало (6300, 84)
        boxes = []
        scores = []
        for row in rows:
            # убираем координаты, только оценки
            class_scores = row[4:]
            car_score = class_scores[self.car_id]
            if car_score <= self.conf:
                continue
            if class_scores.argmax() != self.car_id:
                continue

            center_x, center_y, width, height = map(float, row[:4])
            if width <= 0 or height <= 0:
                continue

            # YOLO задаёт центр рамки, а для NMS нужен левый верхний угол
            x = center_x - width / 2
            y = center_y - height / 2
            boxes.append((x, y, width, height))
            scores.append(float(car_score))

        #NMS_IOU = 0.45
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, NMS_IOU)
        cars = []
        for i in keep:
            box = image.original_box(boxes[i])
            if box is not None:
                cars.append((scores[i], box))
        return cars
