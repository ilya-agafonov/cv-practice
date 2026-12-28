#оценка качества
#Покадровое сопоставление рамок и итоговые метрики
from collections import defaultdict


def load_ground_truth(path):
    truth = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            frame, label, left, top, right, bottom = line.split()
            frame = int(frame)
            x1, y1, x2, y2 = map(int, (left, top, right, bottom))
            if frame < 0 or x2 <= x1 or y2 <= y1:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Некорректная разметка, строка {line_no}") from exc
        if label.upper() == "CAR":
            truth[frame].append((x1, y1, x2, y2))
    return truth


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / (area_a + area_b - intersection)


def calculate_frame_stats(detections, ground_truth, threshold):
    remaining = list(ground_truth)
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if not remaining:
            break
        overlaps = [iou(det.box, box) for box in remaining]
        best = overlaps.index(max(overlaps))
        if overlaps[best] >= threshold:
            remaining.pop(best)
    tp = len(ground_truth) - len(remaining)
    return tp, len(detections) - tp, len(remaining)


def calculate_metrics(tp, fp, fn):
    return dict(TP=tp, FP=fp, FN=fn, TPR=tp/(tp+fn) if tp+fn else None,
                FDR=fp/(tp+fp) if tp+fp else None)


def evaluate_dataset(results, truth, threshold):
    tp = fp = fn = frames = 0
    for frame_id, detections in results:
        a, b, c = calculate_frame_stats(detections, truth.get(frame_id, ()), threshold)
        tp, fp, fn = tp+a, fp+b, fn+c
        frames += 1
    return dict(frames=frames, **calculate_metrics(tp, fp, fn))
