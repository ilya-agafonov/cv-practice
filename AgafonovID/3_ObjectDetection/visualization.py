from __future__ import annotations

import cv2
import numpy as np

from image_utils import Detection


# Возвращает копию изображения с рамками, классами и уверенностью детекций
def draw_rectangles(
    image: np.ndarray,
    detections: list[Detection],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    result = image.copy()
    height, width = result.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        left = int(round(max(0.0, min(float(width - 1), x1))))
        top = int(round(max(0.0, min(float(height - 1), y1))))
        right = int(round(max(0.0, min(float(width - 1), x2))))
        bottom = int(round(max(0.0, min(float(height - 1), y2))))
        cv2.rectangle(result, (left, top), (right, bottom), color, thickness)

        label = f"{detection.label} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        label_top = top - text_height - baseline - 4
        if label_top < 0:
            label_top = min(top + 2, height - text_height - baseline - 4)
        label_bottom = label_top + text_height + baseline + 4
        label_right = min(left + text_width + 4, width - 1)
        cv2.rectangle(result, (left, label_top), (label_right, label_bottom), color, -1)
        cv2.putText(
            result,
            label,
            (left + 2, label_bottom - baseline - 2),
            font,
            font_scale,
            (0, 0, 0),
            font_thickness,
            cv2.LINE_AA,
        )

    return result
