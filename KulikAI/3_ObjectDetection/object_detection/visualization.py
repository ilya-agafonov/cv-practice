from __future__ import annotations

import cv2
import numpy as np

from .utils import Detection


def draw_rectangles(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw the class and confidence on a solid background for each box."""
    result = frame.copy()
    height, width = frame.shape[:2]
    color = (57, 224, 172)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for detection in detections:
        x1, y1, x2, y2 = map(round, detection.box)
        cv2.rectangle(result, (x1, y1), (min(width - 1, x2), min(height - 1, y2)), color, 2)
        text = f"{detection.label} {detection.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, font, 0.5, 1)
        left = max(0, min(x1, width - tw - 8))
        top = y1 - th - baseline - 6
        if top < 0:
            top = y1
        cv2.rectangle(result, (left, top), (left + tw + 8, top + th + baseline + 6), color, -1)
        cv2.putText(result, text, (left + 4, top + th + 3), font, 0.5, (20, 33, 38), 1, cv2.LINE_AA)
    return result
