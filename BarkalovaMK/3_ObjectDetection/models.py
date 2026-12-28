import hashlib
import logging
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np

from data import Image


WEIGHTS = {
    "yolov5s": ("https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.onnx",
                "8bc25a47abdbe2fd23e30eb948746bf856b031ea3cc815166687f52db9f8c659"),
    "yolov8n": ("https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n.onnx",
                "fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a"),
    "yolox_s": ("https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx",
                "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
}


def download(url, output):
    logging.info("Скачивание %s", url)
    try:
        with urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    except (OSError, HTTPException) as exc:
        # На Windows у старой Anaconda может отсутствовать поддержка HTTPS.
        curl = shutil.which("curl.exe") if sys.platform == "win32" else None
        if curl is None:
            raise OSError(f"Не удалось скачать {url}: {exc}") from exc
        output.seek(0)
        output.truncate()
        result = subprocess.run([curl, "--fail", "--silent", "--show-error", "--location",
                                 "--connect-timeout", "30", "--max-time", "600", url], stdout=output)
        if result.returncode:
            raise OSError(f"Не удалось скачать {url} (curl, код {result.returncode})") from exc


def model_weights(root, name):
    path = root / "models" / (name + ".onnx")
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True)
    url, expected_hash = WEIGHTS[name]
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("wb") as stream:
            download(url, stream)
        if hashlib.sha256(staged.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Контрольная сумма загруженной модели {name} не совпадает")
        staged.replace(path)
    return path


@dataclass
class Detection: #хран одно обнаруж-е
    box: tuple #коорд рамки
    score: float #увер-сть модели

#действия, общие для всех 3 моделей
class ModelWrapper(ABC):
    def __init__(self, path, classes, confidence, nms):
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(path, dtype=np.uint8)) #загруж модель
        self.car = classes.index("car") #опр-ся индекс класса
        self.confidence = confidence 
        self.nms = nms

    def set_input(self, frame): #подг кадр чз Image
        self.image = Image(frame, self.size, self.centered)
        self.net.setInput(self.image.blob) #передает тензор в сеть 

    def inference(self, frame):  #подг входа
        self.set_input(frame)
        return self.process_output(self.net.forward())

    @abstractmethod
    def decode(self, output):
        """Вернуть центры и размеры рамок и оценки классов."""

    def process_output(self, output): #вызыв-т декод выхода
        xywh, classes = self.decode(output)
        scores = classes[:, self.car]
        keep = (scores > self.confidence) & (classes.argmax(axis=1) == self.car)
        boxes = self.image.corners(xywh[keep])
        scores = scores[keep]
        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes > 0).all(axis=1)
        boxes, scores = boxes[valid], scores[valid]
        if not len(boxes):
            return []
        rects = np.column_stack((boxes[:, :2], sizes[valid]))
        indices = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), self.confidence, self.nms)
        return [Detection(tuple(boxes[i]), float(scores[i])) for i in np.ravel(indices)]


class YoloV8(ModelWrapper):
    size = (640, 480)
    centered = True

    def decode(self, output):
        if output.shape != (1, 84, 6300):
            raise ValueError(f"Ожидался выход YOLOv8 [1,84,6300], получен {output.shape}")
        rows = output[0].T
        return rows[:, :4], rows[:, 4:]


class YoloX(ModelWrapper):
    size = (640, 640)
    centered = False

    def __init__(self, *args):
        super().__init__(*args)
        grids, steps = [], []
        for stride in (8, 16, 32):
            side = 640 // stride
            y, x = np.indices((side, side))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            steps.append(np.full((side * side, 1), stride))
        self.grid = np.vstack(grids)
        self.stride = np.vstack(steps)

    def decode(self, output):
        if output.shape != (1, 8400, 85):
            raise ValueError(f"Ожидался выход YOLOX [1,8400,85], получен {output.shape}")
        rows = output[0]
        centers = (rows[:, :2] + self.grid) * self.stride
        sizes = np.exp(rows[:, 2:4]) * self.stride
        return np.column_stack((centers, sizes)), rows[:, 5:] * rows[:, 4:5]


class YoloV5(ModelWrapper):
    size = (640, 640)
    centered = True

    def decode(self, output):
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != 85:
            raise ValueError(f"Ожидался выход YOLOv5 [1,N,85], получен {output.shape}")
        rows = output[0]
        return rows[:, :4], rows[:, 4:5] * rows[:, 5:]


DETECTORS = {"yolov5s": YoloV5, "yolov8n": YoloV8, "yolox_s": YoloX}
