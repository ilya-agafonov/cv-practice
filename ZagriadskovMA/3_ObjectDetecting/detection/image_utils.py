import cv2


def draw_rectangles(frame, predictions):
    for det in predictions:
        x, y, x2, y2 = det.box
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"CAR {det.score:.2f}", (x, max(16, y-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return frame
