import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
TEXT_COLOR = (0, 0, 0)
#цвета прямоугольников (BGR), класс получает цвет по своему номеру
COLORS = [(0, 255, 0), (255, 160, 0), (0, 200, 255), (255, 0, 255), (0, 0, 255), (255, 255, 0)]


def draw_rectangles(image, detections, classnames):
    """Рисует на копии изображения прямоугольники и подписи "класс достоверность" на цветном фоне."""
    result = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = COLORS[detection.class_id % len(COLORS)]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        label = f'{classnames[detection.class_id]} {detection.confidence:.2f}'
        (w, h), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, 1)
        top = max(y1, h + baseline) #подпись над прямоугольником, но не выше края кадра
        cv2.rectangle(result, (x1, top - h - baseline), (x1 + w, top), color, cv2.FILLED)
        cv2.putText(result, label, (x1, top - baseline), FONT, FONT_SCALE, TEXT_COLOR, 1, cv2.LINE_AA)
    return result
