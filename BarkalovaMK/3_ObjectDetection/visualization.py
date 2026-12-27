#Отрисовка предсказаний на исходном кадре
import cv2


def draw_rectangles(frame, detections):
    image = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = map(round, det.box)
        cv2.rectangle(image, (x1, y1), (x2-1, y2-1), (30, 210, 80), 2)
        label = f"CAR {det.score:.2f}"
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = max(0, min(x1, image.shape[1]-width-4))
        y = max(y1-3, height+3)
        cv2.rectangle(image, (x, y-height-2), (x+width+4, y+baseline), (30, 210, 80), -1)
        cv2.putText(image, label, (x+2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return image
