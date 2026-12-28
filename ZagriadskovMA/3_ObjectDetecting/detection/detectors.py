"""Детекторы COCO через OpenCV DNN."""
from dataclasses import dataclass
import cv2

from .model_files import model_files


@dataclass(frozen=True)
class Detection:
    box: tuple
    score: float


class ModelWrapper:
    """OpenCV DetectionModel декодирует выходы Region и DetectionOutput."""

    def __init__(self, name, device, weights=None, config=None, car_id=None):
        if weights is None:
            weights, config = model_files(name)
        net = cv2.dnn.readNet(str(weights), str(config or ""))
        targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)
        cuda = cv2.dnn.DNN_TARGET_CUDA in targets
        if device == "cuda" and not cuda:
            raise ValueError("CUDA target unavailable in OpenCV DNN")
        self.device = "cuda" if cuda and device != "cpu" else "cpu"
        if self.device == "cuda":
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        self.model = cv2.dnn_DetectionModel(net)
        sizes = {"ssd300": (300, 300), "faster-rcnn": (800, 600), "yolov3": (416, 416)}
        self.model.setInputParams(size=sizes[name], scale=1/255 if name == "yolov3" else 1,
                                  swapRB=True)
        self.nms = 0.45 if name == "yolov3" else 0.0
        self.car_id = (3 if name == "ssd300" else 2) if car_id is None else car_id

    def detect(self, frame, threshold):
        classes, scores, boxes = self.model.detect(frame, threshold, self.nms)
        return [Detection((int(x), int(y), int(x+w), int(y+h)), float(score))
                for label, score, (x, y, w, h) in zip(classes, scores, boxes)
                if label == self.car_id]
