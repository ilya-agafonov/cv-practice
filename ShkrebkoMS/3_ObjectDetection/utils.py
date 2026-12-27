from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Хранит координаты рамки одного автомобиля и уверенность модели.
@dataclass
class Detection:
    box: tuple[int, int, int, int]
    score: float


# Читаем байты файла и декодируем их в цветное изображение BGR.
def read_image(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Не удалось прочитать {path}")
    return frame


# Сохраняем порядок классов COCO, чтобы индексы совпадали с выходом сети.
def read_classnames(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    names = [line.strip().lower() for line in lines if line.strip()]
    if "car" not in names:
        raise ValueError("В списке классов отсутствует car")
    return names


# Готовит кадр для нейросети и переводит координаты рамок обратно в размер исходного кадра.
class Image:
    def __init__(self, frame, size=640):
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.size = size
        scale = size / max(self.width, self.height)
        self.w = max(1, round(self.width * scale))
        self.h = max(1, round(self.height * scale))
        self.left = (size - self.w) // 2
        self.top = (size - self.h) // 2

    # Сохраняем пропорции, добавляем серые поля и формируем RGB-тензор со значениями от 0 до 1.
    def blob(self):
        resized = cv2.resize(self.frame, (self.w, self.h))
        square = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        square[self.top:self.top+self.h, self.left:self.left+self.w] = resized
        return cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True)

    def restore(self, boxes):
        # Переходим к float32 до умножения, чтобы избежать переполнения float16.
        # Центр и размеры в квадрате -> два угла на исходном кадре.
        boxes = boxes.astype(np.float32, copy=False)
        cx, cy, w, h = boxes.T
        x = (cx - self.left) * self.width / self.w
        y = (cy - self.top) * self.height / self.h
        dx = w * self.width / (2 * self.w)
        dy = h * self.height / (2 * self.h)
        corners = np.column_stack((x-dx, y-dy, x+dx, y+dy))
        limits = [self.width, self.height] * 2
        return np.clip(corners.round(), 0, limits).astype(int)


# На копии кадра рисуем рамки и подписи с уверенностью модели.
def draw_rectangles(frame, detections):
    result = frame.copy()
    green = (90, 225, 90)
    for det in detections:
        x1, y1, x2, y2 = det.box
        cv2.rectangle(result, (x1, y1), (x2-1, y2-1), green, 2)
        text = f"CAR {det.score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w, h), base = cv2.getTextSize(text, font, 0.5, 1)
        x = max(0, min(x1, frame.shape[1] - w - 6))
        y = max(h + 4, y1 - base)
        cv2.rectangle(result, (x, y-h-4), (x+w+6, y+base), green, -1)
        cv2.putText(result, text, (x+3, y-2), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return result
