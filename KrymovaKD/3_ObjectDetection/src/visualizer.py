from __future__ import annotations

from typing import List

import cv2
import numpy as np

from src.detectors import Detection


def draw_rectangles(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Отрисовка окаймляющих прямоугольников, фона подписи и текста (класс + достоверность)."""
    canvas = image.copy()
    box_color = (0, 200, 0)       # Зелёный (BGR)
    text_color = (0, 0, 0)        # Чёрный текст на зелёном фоне
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1

    img_h, img_w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = int(round(det.x1)), int(round(det.y1)), int(round(det.x2)), int(round(det.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

        label = f"{det.class_name} {det.score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # Позиционирование плашки с подписью так, чтобы она не выходила за границы кадра
        label_x = max(0, min(x1, img_w - tw - 6))
        label_y = y1 - 4 if y1 - th - 6 >= 0 else y1 + th + 6

        bg_top_left = (label_x, label_y - th - 4)
        bg_bottom_right = (label_x + tw + 6, label_y + baseline)
        cv2.rectangle(canvas, bg_top_left, bg_bottom_right, box_color, -1)
        cv2.putText(canvas, label, (label_x + 3, label_y - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return canvas