
import cv2


def draw_rectangles(image, detections, color=(0, 200, 0), thickness=2):
    canvas = image.copy()
    img_h, img_w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    for det in detections:
        x1 = max(0, min(int(det.x1), img_w - 1))
        y1 = max(0, min(int(det.y1), img_h - 1))
        x2 = max(0, min(int(det.x2), img_w - 1))
        y2 = max(0, min(int(det.y2), img_h - 1))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name}: {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            font_thickness,
        )
        pad = 4
        box_h = text_h + baseline + pad

        # Если сверху от рамки не хватает места, размещаем подпись внутри рамки
        if y1 - box_h >= 0:
            bg_y1 = y1 - box_h
            bg_y2 = y1
            text_y = y1 - baseline - 2
        else:
            bg_y1 = y1
            bg_y2 = min(img_h - 1, y1 + box_h)
            text_y = min(img_h - 1 - baseline, y1 + text_h + 2)

        bg_x1 = x1
        bg_x2 = min(img_w - 1, x1 + text_w + 2 * pad)
        cv2.rectangle(canvas, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            canvas,
            label,
            (bg_x1 + pad, text_y),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return canvas
