"""Отрисовка результатов детектирования."""
import cv2
import numpy as np

from models import Detection


def draw_rectangles(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Подписывает рамки на кадре, учитывая границы изображения."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (90, 225, 160)
    height, width = frame.shape[:2]
    for det in detections:
        x, y, right, bottom = map(round, det.box)
        cv2.rectangle(frame, (x, y), (min(width-1, right), min(height-1, bottom)), color, 2)
        text = f"{det.label} {det.confidence:.2f}"
        (w, h), baseline = cv2.getTextSize(text, font, 0.5, 1)
        pad = h + baseline + 6
        left = max(0, min(x, width - w - 6))
        top = y - pad if y >= pad else max(0, min(y, height - pad))
        cv2.rectangle(frame, (left, top), (left + w + 6, top + pad), color, -1)
        cv2.putText(frame, text, (left + 3, top + h + 3), font, 0.5, (25, 30, 20), 1, cv2.LINE_AA)
    return frame
