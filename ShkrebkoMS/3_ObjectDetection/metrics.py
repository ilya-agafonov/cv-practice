from collections import defaultdict

import numpy as np


# Группируем эталонные рамки CAR по номерам кадров.
def load_ground_truth(path):
    truth = defaultdict(list)
    with open(path, encoding="utf-8-sig") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                frame, label, x1, y1, x2, y2 = line.split()
                box = tuple(map(int, (x1, y1, x2, y2)))
                frame = int(frame)
            except ValueError as error:
                raise ValueError(f"Ошибка разметки в строке {line_no}") from error
            if label.upper() == "CAR":
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"Некорректная рамка в строке {line_no}")
                truth[frame].append(box)
    return truth


def calculate_iou(box, targets):
    """IoU одной рамки со всеми эталонами кадра."""
    left_top = np.maximum(box[:2], targets[:, :2])
    right_bottom = np.minimum(box[2:], targets[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0), axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    return intersection / (area + areas - intersection)


# Сначала сопоставляем самые уверенные предсказания. Каждый эталон учитываем один раз.
def calculate_frame_stats(detections, actual, threshold):
    targets = np.asarray(actual, dtype=float).reshape(-1, 4)
    free = np.ones(len(targets), dtype=bool)
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if not free.any():
            break
        overlaps = calculate_iou(det.box, targets)
        overlaps[~free] = -1
        best = overlaps.argmax()
        if overlaps[best] >= threshold:
            free[best] = False
    fn = int(free.sum())
    tp = len(actual) - fn
    return tp, len(detections) - tp, fn


# TPR показывает долю найденных машин, FDR — долю ложных обнаружений.
def calculate_metrics(tp, fp, fn):
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr


# Суммируем TP, FP и FN по всем кадрам и только потом вычисляем метрики.
def evaluate_dataset(predictions, truth, threshold):
    tp = fp = fn = 0
    for frame_id, detections in predictions:
        hit, extra, missed = calculate_frame_stats(
            detections, truth.get(frame_id, []), threshold)
        tp += hit
        fp += extra
        fn += missed
    tpr, fdr = calculate_metrics(tp, fp, fn)
    print(f"TP={tp} FP={fp} FN={fn} | TPR={tpr:.5f} FDR={fdr:.5f}")
    return tpr, fdr
