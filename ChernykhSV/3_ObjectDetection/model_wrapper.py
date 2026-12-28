
from abc import ABC, abstractmethod
import cv2
import numpy as np
import os


class ModelWrapper(ABC):

    def __init__(self, models_dir: str = "models", conf_threshold: float = 0.35, nms_threshold: float = 0.45):
        """конструктор класса-обертки для модели детекции объектов

        Args:
            models_dir (str, optional): путь к модели. Defaults to "models".
            conf_threshold (float, optional): порог уверенности. Defaults to 0.35.
            nms_threshold (float, optional): порог подавления максимумов (порог NMS). Defaults to 0.45.

        Raises:
            FileNotFoundError: _description_
        """
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.model_path = os.path.join(models_dir, self.MODEL_FILENAME)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Файл модели не найден: {self.model_path}")

        if hasattr(cv2.dnn, "ENGINE_OPENCV"):
            self.net = cv2.dnn.readNetFromONNX(self.model_path, cv2.dnn.ENGINE_OPENCV)
        elif hasattr(cv2.dnn, "ENGINE_NEW"):
            self.net = cv2.dnn.readNetFromONNX(self.model_path, cv2.dnn.ENGINE_NEW)
        else:
            self.net = cv2.dnn.readNetFromONNX(self.model_path)
  


    def detect(self, frame): # пайплайн
        self.set_input(frame) # предобработка входного кадра
        output = self.inference() # прямой ход модели
        return self.process_output(output, frame.shape) # постобработка 


    @abstractmethod
    def set_input(self): # подготовка входных данных
        pass

    @abstractmethod
    def inference(self): # выполнение прямого хода 
        pass

    @abstractmethod
    def process_output(self): # постобработка
        pass
    
class Yolo26(ModelWrapper):
    MODEL_FILENAME = "yolo26n.onnx"
    INPUT_SIZE = 640
    CAR_CLASS_ID = 2 # айдишник класса легковых автомобилей в датасете MS.COCO

    
    def set_input(self, frame: np.ndarray):
        """Преобразование входного кадра в формат, подходящий для модели YOLO.
            Требуется 640 на 640, BGR -> RGB, нормализация [0, 1], тензор (1, 3, 640, 640)
        Args:
            frame (np.ndarray): кадр изображения.
        """
        height, width = frame.shape[:2]
        size = self.INPUT_SIZE

        # letterbox: масштабирование с сохранением пропорций + серые поля
        gain = min(size / width, size / height) # коэффициент масштабирования
        new_width, new_height = round(width * gain), round(height * gain)
        resized = cv2.resize(frame, (new_width, new_height))

        left = (size - new_width) // 2
        top = (size - new_height) // 2
        padded = cv2.copyMakeBorder(
            resized,
            top, size - new_height - top,
            left, size - new_width - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        # сохраняем параметры масштабирования и смещения для обратного преобразования координат
        self._gain = gain
        self._left = left
        self._top = top

        # перевод в RGB, нормализация [0, 1] и сборка 4D-тензора (1, 3, 640, 640)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False)
        self.net.setInput(blob)

    def inference(self) -> np.ndarray:
        """ Прямой ход модели Yolo26

        Raises:
            ValueError: не тот выход модели (ожидался (1, 300, 6))

        Returns:
            np.ndarray: выход модели в формате (1, 300, 6) - 300 строк по 6 значений: [x1, y1, x2, y2, score, class_id]
        """
        output = self.net.forward() # 
        if output.shape != (1, 300, 6):
            raise ValueError(f"Ожидался end-to-end выход (1, 300, 6), получен {output.shape}")
        return output

    
    def process_output(self, output: np.ndarray, frame_shape: tuple) -> list:
        """ Постобработка Yolo26.

        Args:
            output (np.ndarray): выход модели в формате (1, 300, 6) - 300 строк по 6 значений: [x1, y1, x2, y2, score, class_id]
            frame_shape (tuple): размер исходного кадра (height, width, channels)

        Returns:
            list: словарь для каждого найденного объекта.
        """
        height, width = frame_shape[:2]
        results = []

        # проходим по всем 300 строкам выхода сети
        for row in output[0]:
            x1, y1, x2, y2, score, class_id = row

            # фильтруем по уверенности и классу 'car'
            if score < self.conf_threshold or int(class_id) != self.CAR_CLASS_ID:
                continue

            # переводим координаты прямоугольников с 640x640 обратно на исходный кадр
            x1 = (x1 - self._left) / self._gain
            x2 = (x2 - self._left) / self._gain
            y1 = (y1 - self._top) / self._gain
            y2 = (y2 - self._top) / self._gain

            # обрезаем координаты, чтобы не вышли за границы картинки
            x1 = max(0, min(width, int(round(x1))))
            x2 = max(0, min(width, int(round(x2))))
            y1 = max(0, min(height, int(round(y1))))
            y2 = max(0, min(height, int(round(y2))))

            # отбрасываем пустые/сломанные рамки
            if x2 <= x1 or y2 <= y1:
                continue

            results.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(score),
                "class_id": int(class_id),
                "class_name": "car",
            })

        return results



class RtDetr(ModelWrapper):
    MODEL_FILENAME = "rtdetr-l.onnx"
    INPUT_SIZE = 640
    CAR_CLASS_ID = 2  # индекс класса 'car' в COCO-80

    def set_input(self, frame: np.ndarray):
        # прямой ресайз до 640x640, BGR -> RGB, нормализация [0, 1], тензор (1, 3, 640, 640)
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 255.0,
            size=(self.INPUT_SIZE, self.INPUT_SIZE),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)

    def inference(self) -> np.ndarray:
        output = self.net.forward()
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
            raise ValueError(f"Ожидался выход (1, 300, 6), получен {output.shape}")
        return output

    def process_output(self, output: np.ndarray, frame_shape: tuple) -> list:
        height, width = frame_shape[:2]
        results = []

        # формат строки: [cx, cy, w, h, score, class_id], координаты нормированы в [0, 1]
        for row in output[0]:
            cx, cy, w, h, score, class_id = row

            if score < self.conf_threshold or int(class_id) != self.CAR_CLASS_ID:
                continue

            # переводим из [cx, cy, w, h] (0..1) в [x1, y1, x2, y2] (пиксели кадра)
            x1 = (cx - w / 2.0) * width
            y1 = (cy - h / 2.0) * height
            x2 = (cx + w / 2.0) * width
            y2 = (cy + h / 2.0) * height

            x1 = max(0, min(width, int(round(x1))))
            x2 = max(0, min(width, int(round(x2))))
            y1 = max(0, min(height, int(round(y1))))
            y2 = max(0, min(height, int(round(y2))))

            if x2 <= x1 or y2 <= y1:
                continue

            results.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(score),
                "class_id": int(class_id),
                "class_name": "car",
            })

        return results
        

class Yolo11(ModelWrapper):
    MODEL_FILENAME = "yolo11n.onnx"
    INPUT_SIZE = 640
    CAR_CLASS_ID = 2  # айдишник класса легковых автомобилей в датасете MS.COCO

    def set_input(self, frame: np.ndarray):
        """Преобразование входного кадра в формат, подходящий для модели YOLO11.
            Требуется 640 на 640, BGR -> RGB, нормализация [0, 1], тензор (1, 3, 640, 640)
        Args:
            frame (np.ndarray): кадр изображения.
        """
        height, width = frame.shape[:2]
        size = self.INPUT_SIZE

        # letterbox: масштабирование с сохранением пропорций + серые поля
        gain = min(size / width, size / height)  # коэффициент масштабирования
        new_width, new_height = round(width * gain), round(height * gain)
        resized = cv2.resize(frame, (new_width, new_height))

        left = (size - new_width) // 2
        top = (size - new_height) // 2
        padded = cv2.copyMakeBorder(
            resized,
            top, size - new_height - top,
            left, size - new_width - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        # сохраняем параметры масштабирования и смещения для обратного преобразования координат
        self._gain = gain
        self._left = left
        self._top = top

        # перевод в RGB, нормализация [0, 1] и сборка 4D-тензора (1, 3, 640, 640)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False)
        self.net.setInput(blob)

    def inference(self) -> np.ndarray:
        """Прямой проход модели YOLO11n.

        Raises:
            ValueError: если форма выхода не (1, 84, 8400).

        Returns:
            np.ndarray: выход (1, 84, 8400) — 8400 кандидатов, по 84 значения:
                        [cx, cy, w, h, p_class_0, ..., p_class_79].
        """
        output = self.net.forward()
        if output.shape != (1, 84, 8400):
            raise ValueError(f"Ожидался выход YOLO11 (1, 84, 8400), получен {output.shape}")
        return output

    def process_output(self, output: np.ndarray, frame_shape: tuple) -> list:
        """Постобработка YOLO11n: декодирование, обратный letterbox и NMS."""
        height, width = frame_shape[:2]

        # (1, 84, 8400) -> (84, 8400) -> (8400, 84): каждая строка = один кандидат
        predictions = output[0].T
        class_scores = predictions[:, 4:]

        # для каждого кандидата берем самый вероятный класс и его уверенность
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(predictions)), class_ids]

        # фильтр по классу 'car' (id=2) и порогу уверенности
        mask = (class_ids == self.CAR_CLASS_ID) & (scores >= self.conf_threshold)

        boxes_xywh = []
        confidences = []

        for row, score in zip(predictions[mask], scores[mask]):
            cx, cy, w, h = row[:4]

            # из [cx, cy, w, h] на холсте 640x640 -> [x1, y1, x2, y2] на исходном кадре
            x1 = (cx - w / 2.0 - self._left) / self._gain
            y1 = (cy - h / 2.0 - self._top) / self._gain
            x2 = (cx + w / 2.0 - self._left) / self._gain
            y2 = (cy + h / 2.0 - self._top) / self._gain

            x1 = max(0, min(width, int(round(x1))))
            x2 = max(0, min(width, int(round(x2))))
            y1 = max(0, min(height, int(round(y1))))
            y2 = max(0, min(height, int(round(y2))))

            if x2 <= x1 or y2 <= y1:
                continue

            # cv2.dnn.NMSBoxes ожидает формат [x, y, w, h]
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(float(score))

        if not boxes_xywh:
            return []

        # Подавление немаксимумов (NMS) с реальным использованием self.nms_threshold
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            confidences,
            score_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )
        if len(indices) == 0:
            return []

        results = []
        for idx in np.array(indices).reshape(-1):
            x, y, bw, bh = boxes_xywh[idx]
            results.append({
                "box": (x, y, x + bw, y + bh),
                "confidence": confidences[idx],
                "class_id": self.CAR_CLASS_ID,
                "class_name": "car",
            })

        return results


ACCESS_MODEL_NAME = {'yolo26': Yolo26, 'yolo11': Yolo11, "rtdetr": RtDetr}

def create_model(model_name:str, conf_threshold: float = 0.35, nms_threshold: float = 0.45) -> ModelWrapper:
    model_class = ACCESS_MODEL_NAME[model_name]
    return model_class(conf_threshold=conf_threshold, nms_threshold=nms_threshold)

