"""
Поддерживаются модели: ssd300_vgg16, retinanet_resnet50_fpn_v2, yolov8s.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import os

import cv2
import numpy as np

from image_utils import Image, read_classnames, to_system_path


@dataclass
class Detection:

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str


class ModelWrapper(ABC):

    INPUT_SIZE = (640, 640)
    MEAN = None
    STD = None
    SCALE = 1.0 / 255.0
    SWAP_RB = True
    KEEP_ASPECT = True
    PAD_VALUE = 114

    def __init__(self, weights_path, classes_path, conf_threshold=0.25, nms_threshold=0.45):
        if not os.path.isfile(to_system_path(weights_path)):
            raise FileNotFoundError(f"Файл весов модели не найден: {weights_path}")

        self.weights_path = weights_path
        self.class_names = read_classnames(classes_path)
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold) # порог IoU для non maximum suppression
        self.net = cv2.dnn.readNetFromONNX(weights_path) # непосредственно объект нейросети
        self.output_names = self.net.getUnconnectedOutLayersNames() # список имен выходных слоев сети

    @staticmethod
    def available_names():
        return list(_MODEL_REGISTRY.keys())

    @staticmethod
    def create(model_name, weights_path, classes_path, conf_threshold=0.25, nms_threshold=0.45):
        cls = _MODEL_REGISTRY.get(model_name.lower())
        if cls is None:
            available = ", ".join(ModelWrapper.available_names())
            raise ValueError(f"Неизвестная модель: {model_name}. Допустимые значения: {available}")
        return cls(weights_path, classes_path, conf_threshold=conf_threshold, nms_threshold=nms_threshold)

    def set_input(self, image):
        image_meta = Image(
            image,
            input_size=self.INPUT_SIZE,
            mean=self.MEAN,
            std=self.STD,
            scale=self.SCALE,
            swap_rb=self.SWAP_RB,
            keep_aspect=self.KEEP_ASPECT,
            pad_value=self.PAD_VALUE,
        )
        self.net.setInput(image_meta.to_blob())
        return image_meta

    def inference(self):
        return self.net.forward(self.output_names)

    @abstractmethod
    def process_output(self, outputs, image_meta):
        """Декодирует выход сети, выполняет NMS и пересчет координат."""

    def detect(self, image):
        image_meta = self.set_input(image)
        return self.process_output(self.inference(), image_meta)

    def _get_class_name(self, class_id):
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return str(class_id)

    @staticmethod
    def _split_outputs(outputs, model_name):
        """Разделяет выходы anchor-based модели."""
        bbox_reg = cls_logits = None
        for tensor in outputs:
            if tensor.shape[-1] == 4:
                bbox_reg = tensor[0]
            else:
                cls_logits = tensor[0]
        if bbox_reg is None or cls_logits is None:
            raise ValueError(f"Неожиданная форма выходов сети {model_name}")
        return bbox_reg, cls_logits

    @staticmethod
    def _decode_deltas(anchors_xywh, deltas, weights=(1.0, 1.0, 1.0, 1.0), output_scale=(1.0, 1.0)):
        """Декодирует смещения (dx, dy, dw, dh) относительно начальных окон (cx, cy, w, h) в (x1, y1, x2, y2)."""
        dx = deltas[:, 0] / weights[0]
        dy = deltas[:, 1] / weights[1]
        dw = np.clip(deltas[:, 2] / weights[2], -10.0, 4.135)
        dh = np.clip(deltas[:, 3] / weights[3], -10.0, 4.135)

        pred_cx = anchors_xywh[:, 0] + dx * anchors_xywh[:, 2]
        pred_cy = anchors_xywh[:, 1] + dy * anchors_xywh[:, 3]
        pred_w = anchors_xywh[:, 2] * np.exp(dw)
        pred_h = anchors_xywh[:, 3] * np.exp(dh)

        sx, sy = float(output_scale[0]), float(output_scale[1])
        return np.stack(
            [
                (pred_cx - 0.5 * pred_w) * sx,
                (pred_cy - 0.5 * pred_h) * sy,
                (pred_cx + 0.5 * pred_w) * sx,
                (pred_cy + 0.5 * pred_h) * sy,
            ],
            axis=1,
        )

    def _apply_nms(self, boxes_xyxy, scores, class_ids, image_meta):
        if len(boxes_xyxy) == 0:
            return []

        # сдвиг боксов пропорционально class_id, чтобы NMS подавлял дубликаты по классам
        offsets = class_ids.astype(np.float32) * (float(max(image_meta.input_width, image_meta.input_height)) + 100.0)
        nms_boxes = [
            [
                float(box[0] + off),
                float(box[1] + off),
                max(0.0, float(box[2] - box[0])),
                max(0.0, float(box[3] - box[1])),
            ]
            for box, off in zip(boxes_xyxy, offsets)
        ]

        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf_threshold, self.nms_threshold)
        if len(indices) == 0:
            return []

        keep = np.asarray(indices).reshape(-1)
        restored = image_meta.restore_boxes(boxes_xyxy[keep])

        detections = []
        for (rx1, ry1, rx2, ry2), src_idx in zip(np.rint(restored).astype(int), keep):
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            cid = int(class_ids[src_idx])
            detections.append(Detection(int(rx1), int(ry1), int(rx2), int(ry2), float(scores[src_idx]), cid, self._get_class_name(cid)))

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections


class SSD300VGG16Wrapper(ModelWrapper):
    """SSD300-VGG16 (300x300, 8732 default boxes)."""

    INPUT_SIZE = (300, 300)
    MEAN = (0.48235, 0.45882, 0.40784)
    STD = (1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0)
    KEEP_ASPECT = False
    BOX_WEIGHTS = (10.0, 10.0, 5.0, 5.0)

    def __init__(self, weights_path, classes_path, conf_threshold=0.25, nms_threshold=0.45):
        super().__init__(weights_path, classes_path, conf_threshold, nms_threshold)
        self.default_boxes = self._build_default_boxes()

    def _build_default_boxes(self):
        """Генерирует 8732 прямоугольника по умолчанию в формате (cx, cy, w, h)."""
        feature_maps = [38, 19, 10, 5, 3, 1] # выходы сверточных слоев VGG16
        steps = [8, 16, 32, 64, 100, 300]
        scales = [0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05]
        aspect_ratios = [[2], [2, 3], [2, 3], [2, 3], [2], [2]]

        boxes = []
        for idx, fm_size in enumerate(feature_maps):
            fk = 300.0 / float(steps[idx])
            sk1, sk2 = scales[idx], scales[idx + 1]
            wh_pairs = [(sk1, sk1), (math.sqrt(sk1 * sk2), math.sqrt(sk1 * sk2))] # малый и средний квадраты
            for ar in aspect_ratios[idx]:
                sq = math.sqrt(float(ar))
                wh_pairs.extend([(sk1 * sq, sk1 / sq), (sk1 / sq, sk1 * sq)]) # широкий и высокий прямоугольники

            for y in range(fm_size):
                cy = (float(y) + 0.5) / fk
                for x in range(fm_size):
                    cx = (float(x) + 0.5) / fk
                    boxes.extend([cx, cy, w, h] for w, h in wh_pairs)

        return np.clip(np.asarray(boxes, dtype=np.float32), 0.0, 1.0)

    def process_output(self, outputs, image_meta):
        bbox_reg, cls_logits = self._split_outputs(outputs, "SSD300-VGG16")
        exp_scores = np.exp(cls_logits - np.max(cls_logits, axis=1, keepdims=True)) # числитель softmax для conf классификатора
        fg_probs = (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[:, 1:]  # foreground probs без класса фона 0

        box_indices, fg_cls_indices = np.where(fg_probs >= self.conf_threshold)
        if len(box_indices) == 0:
            return []

        boxes_xyxy = self._decode_deltas(
            self.default_boxes[box_indices],
            bbox_reg[box_indices],
            weights=self.BOX_WEIGHTS,
            output_scale=self.INPUT_SIZE,
        )
        return self._apply_nms(boxes_xyxy, fg_probs[box_indices, fg_cls_indices], fg_cls_indices + 1, image_meta)


class RetinaNetWrapper(ModelWrapper):
    """ResNet50-FPN v2 (512x384, 5 уровней FPN)."""
    INPUT_SIZE = (512, 384)
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    PAD_VALUE = 0
    MAX_CANDIDATES = 1000

    def __init__(self, weights_path, classes_path, conf_threshold=0.25, nms_threshold=0.45):
        super().__init__(weights_path, classes_path, conf_threshold, nms_threshold)
        self.anchors_xywh = self._build_fpn_anchors()

    def _build_fpn_anchors(self): # Feature Pyramid Network - пирамида с обратной связью (5 уровней)
        level_specs = [
            (64, 48, 8, (32, 40, 50)), # w h step базовые размеры
            (32, 24, 16, (64, 80, 101)),
            (16, 12, 32, (128, 161, 203)),
            (8, 6, 64, (256, 322, 406)),
            (4, 3, 128, (512, 645, 812)),
        ]
        all_anchors = []
        for feat_w, feat_h, stride, sizes in level_specs:
            base_wh = np.asarray( # широкий + квадрат + высокий 
                [[size / math.sqrt(ar), size * math.sqrt(ar)] for ar in (0.5, 1.0, 2.0) for size in sizes],
                dtype=np.float32,
            )
            grid_x, grid_y = np.meshgrid(
                np.arange(0, feat_w, dtype=np.float32) * float(stride),
                np.arange(0, feat_h, dtype=np.float32) * float(stride),
            )
            centers = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1)
            level = np.concatenate(
                [
                    np.broadcast_to(centers[:, None, :], (len(centers), len(base_wh), 2)), # дублируем центры по окнам
                    np.broadcast_to(base_wh[None, :, :], (len(centers), len(base_wh), 2)), # дублируем окна по центрам
                ],
                axis=2, # итого после конкатенации будет по 9 окон для каждого центра
            )
            all_anchors.append(level.reshape(-1, 4))
        return np.concatenate(all_anchors, axis=0)

    def process_output(self, outputs, image_meta):
        bbox_reg, cls_logits = self._split_outputs(outputs, "RetinaNet")
        probs = 1.0 / (1.0 + np.exp(-np.clip(cls_logits, -50.0, 50.0))) # сигмоида

        anchor_indices, class_ids = np.where(probs >= self.conf_threshold)
        if len(anchor_indices) == 0:
            return []

        scores = probs[anchor_indices, class_ids]
        if len(scores) > self.MAX_CANDIDATES:
            top = np.argsort(scores)[::-1][:self.MAX_CANDIDATES]
            anchor_indices, class_ids, scores = anchor_indices[top], class_ids[top], scores[top]

        boxes_xyxy = self._decode_deltas(self.anchors_xywh[anchor_indices], bbox_reg[anchor_indices])
        return self._apply_nms(boxes_xyxy, scores, class_ids, image_meta)


class YOLOv8Wrapper(ModelWrapper):
    """YOLOv8s (640x640, anchor-free)."""

    INPUT_SIZE = (640, 640)

    def process_output(self, outputs, image_meta):
        raw = outputs[0]
        if raw.ndim != 3:
            raise ValueError(f"Неожиданная форма выхода YOLOv8: {raw.shape}")

        preds = raw[0].T  # (1, 84, 8400) -> (8400, 84), по 4 координаты бокса (xywh) с 80 классами
        class_ids = np.argmax(preds[:, 4:], axis=1) # макс. уверенность для каждой строки
        scores = preds[np.arange(len(preds)), 4 + class_ids]

        mask = scores >= self.conf_threshold
        if not np.any(mask):
            return []

        cx, cy, w, h = preds[mask, :4].T
        boxes_xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
        return self._apply_nms(boxes_xyxy, scores[mask], class_ids[mask], image_meta)


_MODEL_REGISTRY = {
    "ssd300_vgg16": SSD300VGG16Wrapper,
    "retinanet_resnet50_fpn_v2": RetinaNetWrapper,
    "yolov8s": YOLOv8Wrapper,
}
