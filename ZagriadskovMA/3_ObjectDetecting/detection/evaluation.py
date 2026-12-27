"""Сопоставление предсказаний с разметкой MOV03478."""
from collections import defaultdict


def load_ground_truth(path):
    truth = defaultdict(list)
    with path.open() as file:
        for line in file:
            frame, label, *coords = line.split()
            if label == "CAR":
                truth[int(frame)].append(tuple(map(int, coords)))
    return truth


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = sum((x2-x1)*(y2-y1) for x1,y1,x2,y2 in (a,b)) - intersection
    return intersection / union if union else 0


def calculate_frame_stats(predictions, actual, threshold):
    remaining = list(actual)
    tp = 0
    for detection in sorted(predictions, key=lambda d: d.score, reverse=True):
        if remaining:
            best = max(remaining, key=lambda box: iou(box, detection.box))
            if iou(best, detection.box) >= threshold:
                remaining.remove(best)
                tp += 1
    return tp, len(predictions)-tp, len(remaining)
