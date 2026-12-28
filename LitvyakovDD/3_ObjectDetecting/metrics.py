def load_ground_truth(path):
    cars = {}
    with open(path, encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                frame, label, *coords = line.split()
                frame = int(frame)
                x1, y1, x2, y2 = map(int, coords)
                if frame < 0 or not (0 <= x1 < x2 and 0 <= y1 < y2):
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"{path}, строка {number} — некорректная разметка") from error
            if label.upper() == "CAR":
                if frame not in cars:
                    cars[frame] = []
                cars[frame].append((x1, y1, x2, y2))
    return cars


def iou(a, b):
    """IoU — доля общей площади двух прямоугольников в их объединении."""
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    width = max(0, right - left)
    height = max(0, bottom - top)
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union


def calculate_frame_stats(detections, truth):
    remaining = truth.copy()
    tp = 0
    ordered = sorted(detections, key=lambda pair: pair[0], reverse=True)
    for score, box in ordered:
        if not remaining:
            break
        best_iou = 0
        best_target = None
        for target in remaining:
            overlap = iou(box, target)
            if overlap > best_iou:
                best_iou = overlap
                best_target = target

        if best_iou >= 0.5:
            tp += 1
            remaining.remove(best_target)

    fp = len(detections) - tp
    fn = len(remaining)
    return tp, fp, fn


def calculate_metrics(tp, fp, fn):
    actual_cars = tp + fn
    predicted_cars = tp + fp
    tpr = 0
    fdr = 0
    if actual_cars > 0:
        tpr = tp / actual_cars
    if predicted_cars > 0:
        fdr = fp / predicted_cars
    return tpr, fdr
