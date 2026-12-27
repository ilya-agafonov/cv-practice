"""
Функция отображения результатов детектирования на изображении:
отрисовка прямоугольников, подписей класса/достоверности и фона подписи.
"""
import cv2
import numpy as np

# Палитра цветов для известных классов (BGR)
CLASS_COLORS = {
    "car": (60, 220, 60),
    "bus": (60, 130, 255),
    "truck": (200, 130, 0),
    "motorcycle": (255, 100, 200),
    "person": (0, 200, 255),
}

# Резервная палитра для прочих классов (BGR)
FALLBACK_COLORS = [
    (60, 220, 60), (60, 130, 255), (200, 130, 0), (255, 100, 200),
    (0, 200, 255), (0, 100, 255), (240, 240, 60), (130, 0, 200),
]


def _color_for(class_name):
    """Возвращает цвет рамки и подписи для класса."""
    color = CLASS_COLORS.get(class_name.lower())
    if color is not None:
        return color
    idx = sum(map(ord, class_name)) % len(FALLBACK_COLORS)
    return FALLBACK_COLORS[idx]


def draw_rectangles(image, detections, thickness=2, font_scale=0.55,
                    draw_background=True, draw_labels=True):
    """Отрисовывает прямоугольники детекций, подписи и фон подписей на изображении.

    Возле каждого прямоугольника выводится подпись вида "car 0.87" - класс
    транспортного средства и достоверность, выданная моделью детектирования.

    :param image: изображение BGR (H, W, 3)
    :param detections: список Detection
    :param thickness: толщина линии прямоугольника
    :param font_scale: масштаб шрифта подписи
    :param draw_background: рисовать заливку под текстом подписи
    :param draw_labels: выводить подписи классов
    :return: копия изображения с отрисованными прямоугольниками
    """
    result = np.ascontiguousarray(image).copy()
    for det in detections:
        color = _color_for(det.class_name)
        x1, y1, x2, y2 = int(round(det.x1)), int(round(det.y1)), \
            int(round(det.x2)), int(round(det.y2))
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)

        if draw_labels:
            label = "%s %.2f" % (det.class_name, det.confidence)
            margin = 3
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            # фон подписи: располагается над верхней границей прямоугольника,
            # если это возможно, иначе - внутри
            text_y = y1 - baseline - margin
            if text_y - text_h < 0:
                text_y = y1 + text_h + baseline + margin
            if draw_background:
                cv2.rectangle(result,
                              (x1, text_y - text_h - margin),
                              (x1 + text_w + margin, text_y + baseline),
                              color, cv2.FILLED)
                text_color = (20, 20, 20)
            else:
                text_color = color
            cv2.putText(result, label, (x1 + margin // 2, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        text_color, 1, cv2.LINE_AA)
    return result
