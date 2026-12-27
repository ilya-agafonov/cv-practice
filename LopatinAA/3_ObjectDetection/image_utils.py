"""
Утилиты для работы с изображениями и предобработки под OpenCV DNN.
"""

import os

import cv2
import numpy as np

# Допустимые расширения файлов изображений
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def to_system_path(path):
    if os.name != "nt" or path.startswith("\\\\?\\"):
        return path
    return "\\\\?\\" + os.path.abspath(path)


def read_image(path):
    system_path = to_system_path(path)
    if not os.path.isfile(system_path):
        raise FileNotFoundError(f"Файл изображения не найден: {path}")

    data = np.fromfile(system_path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return image


def read_classnames(path):
    """Читает список имен классов из текстового файла."""
    system_path = to_system_path(path)
    if not os.path.isfile(system_path):
        raise FileNotFoundError(f"Файл классов не найден: {path}")

    names = []
    with open(system_path, "r", encoding="utf-8") as file:
        for line in file:
            name = line.strip()
            if len(name) > 0:
                names.append(name)

    if len(names) == 0:
        raise ValueError(f"Файл классов пуст: {path}")
    return names


# ---------------------------------------------------------------------------
# Предобработка изображения для OpenCV DNN
# ---------------------------------------------------------------------------

class Image:

    def __init__(
        self,
        bgr_image,
        input_size, # размер входа нейросети
        mean=None, # RGB массив центрирования яркостей каналов
        std=None, # RGB массив нормировки яркостей каналов
        scale=1.0 / 255.0,
        swap_rb=True,
        keep_aspect=False, # формат ресайза - False для SSD (заливка), True для RetinaNet и Yolo (пропорциональное масштабирование)
        pad_value=114, # цвет заливки пустоты после масштабирования
    ):
        if bgr_image is None or bgr_image.ndim != 3:
            raise ValueError("Ожидается трехканальное BGR-изображение")

        self.orig_image = bgr_image
        self.orig_height = int(bgr_image.shape[0])
        self.orig_width = int(bgr_image.shape[1])
        self.input_width = int(input_size[0])
        self.input_height = int(input_size[1])

        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError("Размеры входа сети должны быть положительными")

        if keep_aspect:
            ratio_w = float(self.input_width) / float(self.orig_width)
            ratio_h = float(self.input_height) / float(self.orig_height)
            ratio = min(ratio_w, ratio_h)
            new_w = int(round(self.orig_width * ratio))
            new_h = int(round(self.orig_height * ratio))

            resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full(
                (self.input_height, self.input_width, 3),
                pad_value,
                dtype=np.uint8,
            )
            self.pad_x = (self.input_width - new_w) // 2
            self.pad_y = (self.input_height - new_h) // 2
            canvas[self.pad_y:self.pad_y + new_h, self.pad_x:self.pad_x + new_w] = resized

            self.scale_x = ratio
            self.scale_y = ratio
            prepared = canvas
        else:
            prepared = cv2.resize(
                bgr_image,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            self.pad_x = 0
            self.pad_y = 0
            self.scale_x = float(self.input_width) / float(self.orig_width)
            self.scale_y = float(self.input_height) / float(self.orig_height)

        if swap_rb:
            prepared = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)

        tensor = prepared.astype(np.float32) * np.float32(scale)
        if mean is not None:
            mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
            tensor = tensor - mean_arr
        if std is not None:
            std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
            tensor = tensor / std_arr

        # Перестановка осей HWC -> CHW и добавление размерности выборки (1, C, H, W)
        chw = np.transpose(tensor, (2, 0, 1))
        self.blob = np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)

    def to_blob(self):
        return self.blob

    def restore_boxes(self, boxes):
        """Переводит прямоугольники (N, 4) из координат входа сети в координаты исходного кадра."""
        arr = np.asarray(boxes, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, 4), dtype=np.float32)

        restored = arr.copy()
        restored[:, 0] = (restored[:, 0] - float(self.pad_x)) / float(self.scale_x)
        restored[:, 1] = (restored[:, 1] - float(self.pad_y)) / float(self.scale_y)
        restored[:, 2] = (restored[:, 2] - float(self.pad_x)) / float(self.scale_x)
        restored[:, 3] = (restored[:, 3] - float(self.pad_y)) / float(self.scale_y)

        restored[:, 0] = np.clip(restored[:, 0], 0.0, float(self.orig_width))
        restored[:, 1] = np.clip(restored[:, 1], 0.0, float(self.orig_height))
        restored[:, 2] = np.clip(restored[:, 2], 0.0, float(self.orig_width))
        restored[:, 3] = np.clip(restored[:, 3], 0.0, float(self.orig_height))
        return restored
