import os
from collections import defaultdict


def load_ground_truth(path, class_name='CAR'):
    """Читает разметку "<id кадра> <класс> <x1> <y1> <x2> <y2>".
    Возвращает словарь {id кадра: список прямоугольников (x1, y1, x2, y2)} только для класса class_name."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Файл разметки не найден: {path}')
    ground_truth = defaultdict(list)
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(f'{path}, строка {number}: ожидалось 6 полей, получено {len(parts)}')
            if parts[1] == class_name:
                ground_truth[int(parts[0])].append(tuple(float(v) for v in parts[2:]))
    return ground_truth


def iou(a, b):
    """Отношение площади пересечения прямоугольников к площади их объединения."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def calculate_frame_stats(detections, ground_truth, iou_threshold=0.5):
    """TP, FP, FN для одного кадра. Детекции (в порядке убывания достоверности) жадно сопоставляются
    с еще не занятыми прямоугольниками разметки: пара с IoU >= iou_threshold дает TP."""
    matched = set()
    for box in detections:
        best, best_iou = None, iou_threshold
        for j, gt_box in enumerate(ground_truth):
            if j in matched:
                continue
            value = iou(box, gt_box)
            if value >= best_iou:
                best, best_iou = j, value
        if best is not None:
            matched.add(best)
    tp = len(matched)
    return tp, len(detections) - tp, len(ground_truth) - tp


def evaluate_dataset(frames_detections, ground_truth, class_id, iou_threshold=0.5):
    """Суммарные TP, FP, FN по всем кадрам. Номер кадра = его позиция в последовательности,
    учитываются только детекции класса class_id."""
    tp = fp = fn = 0
    for frame_id, detections in enumerate(frames_detections):
        detections = sorted((d for d in detections if d.class_id == class_id), key=lambda d: -d.confidence)
        frame_tp, frame_fp, frame_fn = calculate_frame_stats([d.box for d in detections],
                                                             ground_truth.get(frame_id, []), iou_threshold)
        tp += frame_tp
        fp += frame_fp
        fn += frame_fn
    return tp, fp, fn


def calculate_metrics(tp, fp, fn):
    """TPR = TP / (TP + FN) - доля найденных объектов, FDR = FP / (TP + FP) - доля ложных срабатываний."""
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr
