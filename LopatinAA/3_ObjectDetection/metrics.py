"""
IoU, TPR, FDR.
"""

import os

from image_utils import to_system_path


def _extract_coords(box):
    """Извлекает (x1, y1, x2, y2) из объекта Detection или массива."""
    if hasattr(box, "x1"):
        return float(box.x1), float(box.y1), float(box.x2), float(box.y2)
    return float(box[0]), float(box[1]), float(box[2]), float(box[3])


def load_ground_truth(path, target_class="CAR"):
    """Читает разметку прямоугольников из текстового файла формата <frame> <cls> <x1> <y1> <x2> <y2>."""
    system_path = to_system_path(path)
    if not os.path.isfile(system_path):
        raise FileNotFoundError(f"Файл разметки не найден: {path}")

    gt_by_frame = {}
    with open(system_path, "r", encoding="utf-8") as file:
        for line_num, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if len(line) == 0:
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(
                    f"Некорректный формат строки {line_num} в разметке {path}: {raw_line!r}"
                )
            try:
                frame_id = int(parts[0])
                class_name = parts[1]
                x1 = int(parts[2])
                y1 = int(parts[3])
                x2 = int(parts[4])
                y2 = int(parts[5])
            except ValueError as error:
                raise ValueError(
                    f"Ошибка разбора чисел в строке {line_num} файла {path}: {error}"
                ) from error

            if target_class is not None and class_name != target_class:
                continue

            if frame_id not in gt_by_frame:
                gt_by_frame[frame_id] = []
            gt_by_frame[frame_id].append((x1, y1, x2, y2))

    return gt_by_frame


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = _extract_coords(box_a)
    bx1, by1, bx2, by2 = _extract_coords(box_b)

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def calculate_frame_stats(pred_boxes, gt_boxes, iou_threshold=0.5):
    """Подсчитывает TP, FP, FN для одного кадра."""
    sorted_preds = sorted(
        pred_boxes,
        key=lambda item: float(getattr(item, "confidence", 1.0)),
        reverse=True,
    )
    matched = [False] * len(gt_boxes)
    tp = 0
    fp = 0

    for pred in sorted_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if matched[idx]:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx != -1 and best_iou >= iou_threshold:
            matched[best_idx] = True
            tp += 1
        else:
            fp += 1

    fn = 0
    for is_matched in matched:
        if not is_matched:
            fn += 1

    return tp, fp, fn


def evaluate_dataset(predictions_by_frame, ground_truth_by_frame, frame_ids, iou_threshold=0.5):
    """Агрегирует TP, FP, FN по всем обработанным кадрам набора данных."""
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for frame_id in frame_ids:
        preds = predictions_by_frame.get(frame_id, [])
        gts = ground_truth_by_frame.get(frame_id, [])
        tp, fp, fn = calculate_frame_stats(preds, gts, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    return total_tp, total_fp, total_fn


def calculate_metrics(tp, fp, fn):
    """Вычисляет TPR и FDR."""
    tp_fn = tp + fn
    tp_fp = tp + fp
    tpr = float(tp) / float(tp_fn) if tp_fn > 0 else 0.0
    fdr = float(fp) / float(tp_fp) if tp_fp > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tpr": tpr,
        "fdr": fdr,
    }
