"""
Вспомогательные утилиты для работы с изображениями:
чтение изображения, класс предобработки Image (нормализация и преобразование
в четырёхмерный тензор), чтение имён классов из файла.
"""
import cv2
import numpy as np


def read_image(path):
    """Читает изображение из файла в формате BGR (OpenCV).

    :param path: путь к файлу изображения
    :return: ndarray формы (H, W, 3), dtype uint8
    :raises FileNotFoundError: если файл не существует
    :raises ValueError: если файл не удалось разобрать как изображение
    """
    if not isinstance(path, str):
        raise TypeError("Путь к изображению должен быть строкой")
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать изображение: %s" % path)
    return image


class Image:
    """Обёртка над изображением с операциями препроцессинга для cv2.dnn.

    Последовательность преобразований (аналог cv2.dnn.blobFromImage):
      1. resize()      - приведение к входному размеру сети (опционально
                         letterbox с сохранением пропорций);
      2. normalize()   - нормализация: (data - mean) * scale и перестановка
                         каналов BGR -> RGB (swap_rb);
      3. to_4d_tensor() - преобразование в четырёхмерный тензор формы
                         (1, C, H, W), обрабатываемый модулем DNN OpenCV.

    Параметры letterbox-преобразования (масштаб и сдвиги) сохраняются
    в self.transform и используются для обратного пересчёта координат
    прямоугольников в систему координат исходного кадра.
    """

    def __init__(self, data):
        if not isinstance(data, np.ndarray) or data.ndim != 3:
            raise ValueError("Image ожидает ndarray формы (H, W, C)")
        self.data = data
        # параметры последнего преобразования: {"scale", "pad_x", "pad_y", "letterbox"}
        self.transform = {"scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "letterbox": False}

    @property
    def shape(self):
        return self.data.shape

    def resize(self, size, letterbox=False, pad_color=114):
        """Приводит изображение к размеру (width, height).

        :param size: кортеж (width, height)
        :param letterbox: если True, изображение масштабируется с сохранением
            пропорций и дополняется цветом pad_color (стиль YOLO/Darknet)
        :return: self
        """
        width, height = int(size[0]), int(size[1])
        if letterbox:
            h, w = self.data.shape[:2]
            scale = min(width / w, height / h)
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            resized = cv2.resize(self.data, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((height, width, 3), pad_color, dtype=np.uint8)
            pad_x = (width - new_w) // 2
            pad_y = (height - new_h) // 2
            canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
            self.data = canvas
            self.transform = {"scale": scale, "pad_x": pad_x, "pad_y": pad_y,
                              "letterbox": True}
        else:
            h, w = self.data.shape[:2]
            self.data = cv2.resize(self.data, (width, height), interpolation=cv2.INTER_LINEAR)
            self.transform = {"scale": width / w, "pad_x": 0.0, "pad_y": 0.0,
                              "letterbox": False}
        return self

    def normalize(self, scale=1.0, mean=(0.0, 0.0, 0.0), swap_rb=False):
        """Нормализация: (data - mean) * scale, при swap_rb каналы BGR -> RGB.

        :param scale: масштабирующий множитель; допускается скаляр или
            кортеж из трёх значений (отдельный множитель на канал BGR/G/B)
        :param mean: вычитаемое среднее по каналам (BGR или RGB - до перестановки)
        :param swap_rb: переставить каналы (BGR -> RGB)
        :return: self
        """
        data = self.data.astype(np.float32)
        data = (data - np.array(mean, dtype=np.float32)) * np.asarray(scale, dtype=np.float32)
        if swap_rb:
            data = data[:, :, ::-1]
        self.data = np.ascontiguousarray(data)
        return self

    def to_4d_tensor(self):
        """Преобразует изображение в четырёхмерный тензор (1, C, H, W) float32."""
        tensor = self.data.transpose(2, 0, 1)  # HWC -> CHW
        return tensor.astype(np.float32)[np.newaxis, ...]


class ClassNames:
    """Имена классов модели с поддержкой двух форматов файлов.

    Формат 1: строки "<id> <name>" (например, карта COCO-90 для SSD).
    Формат 2: одна строка - одно имя, индекс строки = номер класса
              (например, список COCO-80 для YOLO).
    """

    def __init__(self, mapping):
        self._names = dict(mapping)          # {int id: str name}
        self._lower_index = {}
        for class_id, name in self._names.items():
            self._lower_index.setdefault(name.lower(), class_id)

    def resolve(self, class_id):
        """Возвращает имя класса по его номеру (или строковое представление)."""
        return self._names.get(int(class_id), str(class_id))

    def lookup(self, name):
        """Возвращает номер класса по имени (без учёта регистра) или None."""
        return self._lower_index.get(str(name).lower())

    def __contains__(self, name):
        return str(name).lower() in self._lower_index

    def __len__(self):
        return len(self._names)

    def __repr__(self):
        return "ClassNames(%d классов)" % len(self._names)


def read_classnames(path):
    """Читает имена классов из текстового файла.

    Поддерживаются форматы:
      "<id> <name>" - номер класса задаётся явно (COCO-90: строки 1..90 с пропусками);
      "<name>"      - номер класса равен номеру строки (с нуля, COCO-80).

    :param path: путь к файлу
    :return: объект ClassNames
    """
    mapping = {}
    auto_index = 0
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].lstrip("-").isdigit():
                mapping[int(parts[0])] = parts[1].strip()
            else:
                mapping[auto_index] = line
            auto_index += 1
    if not mapping:
        raise ValueError("Файл классов пуст: %s" % path)
    return ClassNames(mapping)


def natural_sort_key(filename):
    """Ключ естественной сортировки: frame_2.png идёт раньше frame_10.png."""
    import re
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(filename))]
