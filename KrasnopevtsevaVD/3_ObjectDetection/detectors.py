from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np


def read_classnames(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


class Image:

    def __init__(self, image: np.ndarray):
        self.image = image          
        self.orig_h, self.orig_w = image.shape[:2]
        self.scale = 1.0            
        self.pad_x = 0             
        self.pad_y = 0              
        self.input_w = 0
        self.input_h = 0

    def to_blob(self, input_w: int, input_h: int, scale_values=None, swap_rb: bool = True) -> np.ndarray:

        self.input_w, self.input_h = input_w, input_h

        r = min(input_w / self.orig_w, input_h / self.orig_h)
        new_w, new_h = int(round(self.orig_w * r)), int(round(self.orig_h * r))
        resized = cv2.resize(self.image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = input_w - new_w
        pad_h = input_h - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

        self.scale = r
        self.pad_x = left
        self.pad_y = top

        scale = 1.0 / 255.0 if scale_values is None else scale_values
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=scale,
            size=(input_w, input_h),
            mean=(0, 0, 0),
            swapRB=swap_rb,
            crop=False,
        )
        return blob

    def boxes_to_orig(self, boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return boxes
        b = boxes.astype(np.float32).copy()
        b[:, [0, 2]] -= self.pad_x
        b[:, [1, 3]] -= self.pad_y
        b /= self.scale
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, self.orig_w)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, self.orig_h)
        return b



@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str = ""

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


class ModelWrapper(ABC):

    names_file = "coco.names"
    car_class_id = 2
    target_class = "car"
    conf_threshold = 0.25
    nms_threshold = 0.45

    def __init__(self, model_path: str, class_names: list[str],
                 conf_threshold: float = 0.25, nms_threshold: float = 0.45):
        self.model_path = model_path
        self.class_names = class_names
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.out_names = self.net.getUnconnectedOutLayersNames()
        self._last_image: Image | None = None

    def set_input(self, image: Image) -> None:
        blob = self.prepare_blob(image)
        self.net.setInput(blob)
        self._last_image = image

    @abstractmethod
    def prepare_blob(self, image: Image) -> np.ndarray:
        ...

    def inference(self) -> list[np.ndarray]:
        return self.net.forward(self.out_names)

    def process_output(self, outputs: list[np.ndarray]) -> list[Detection]:
        if self._last_image is None:
            raise RuntimeError("set_input() не вызывался")
        dets = self.decode(outputs)
        dets = [d for d in dets if d.score >= self.conf_threshold]
        dets = self.apply_nms(dets)
        return dets

    @abstractmethod
    def decode(self, outputs: list[np.ndarray]) -> list[Detection]:
        """Разбор сырых выходов сети в список Detection (до NMS)."""

    def apply_nms(self, dets: list[Detection]) -> list[Detection]:
        if not dets:
            return []
        boxes = np.array([[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in dets], dtype=np.float32)
        scores = np.array([d.score for d in dets], dtype=np.float32)
        idxs = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(),
            self.conf_threshold, self.nms_threshold,
        )
        if len(idxs) == 0:
            return []
        idxs = np.array(idxs).flatten()
        return [dets[i] for i in idxs]
    
    def detect(self, image: Image) -> list[Detection]:
        self.set_input(image)
        outs = self.inference()
        return self.process_output(outs)



class YoloV5Wrapper(ModelWrapper):

    names_file = "coco.names"
    car_class_id = 2

    def __init__(self, model_path: str, class_names: list[str],
                 conf_threshold: float = 0.25, nms_threshold: float = 0.45,
                 input_size: tuple[int, int] = (640, 640)):
        super().__init__(model_path, class_names, conf_threshold, nms_threshold)
        self.input_w, self.input_h = input_size

    def prepare_blob(self, image: Image) -> np.ndarray:
        #  RGB, /255, NCHW 640x640
        return image.to_blob(self.input_w, self.input_h, scale_values=1.0 / 255.0, swap_rb=True)

    def decode(self, outputs: list[np.ndarray]) -> list[Detection]:
        out = outputs[0]
        # ожидаем [1, 84, 8400] - [8400, 84]
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] == 84 and out.shape[1] != 84:
            out = out.T  # [8400, 84]
        boxes_xywh = out[:, :4]      # cx, cy, w, h в пикселях входа
        cls_scores = out[:, 4:]      # 80 классов

        car_scores = cls_scores[:, self.car_class_id]
        mask = car_scores >= self.conf_threshold
        if not np.any(mask):
            return []

        xywh = boxes_xywh[mask]
        scores = car_scores[mask]

        # cx,cy,w,h - x1,y1,x2,y2
        cx, cy, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        boxes = self._last_image.boxes_to_orig(boxes)

        name = self.class_names[self.car_class_id] if self.car_class_id < len(self.class_names) else "car"
        return [
            Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                      float(s), self.car_class_id, name)
            for b, s in zip(boxes, scores)
        ]

