from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from src.detectors import Detection

Box = Tuple[float, float, float, float]


def load_ground_truth(annotations_path: str | Path, target_class: str = "CAR") -> Dict[int, List[Box]]:
    """
    Загрузка разметки из файла формата:
    <frame_id> <class> <x1> <y1> <x2> <y2>
    Сохраняются только объекты класса target_class (по умолчанию CAR).
    """
    path = Path(annotations_path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл разметки не найден: {path}")

    gt_by_frame: Dict[int, List[Box]] = defaultdict(list)
    target_upper = target_class.upper()

    with path.open("r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Неверный формат разметки в строке {line_num}: '{line}'")

            frame_id = int(parts[0])
            cls_name = parts[1].upper()
            x1, y1, x2, y2 = map(float, parts[2:6])

            if cls_name == target_upper:
                gt_by_frame[frame_id].append((x1, y1, x2, y2))

    return dict(gt_by_frame)


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Вычисление Intersection over Union (IoU) для двух прямоугольников (x1, y1, x2, y2)."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def calculate_frame_stats(
    detections: List[Detection],
    gt_boxes: List[Box],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    """Подсчёт TP, FP, FN для одного кадра методом жадного сопоставления по убыванию уверенности."""
    sorted_dets = sorted(detections, key=lambda d: d.score, reverse=True)
    matched_gt = set()

    tp = 0
    fp = 0

    for det in sorted_dets:
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou_val = compute_iou(det.box, gt_box)
            if iou_val > best_iou:
                best_iou = iou_val
                best_gt_idx = idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def calculate_metrics(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    """Вычисление итоговых метрик качества TPR и FDR."""
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    fdr = fp / (tp + fp) if (tp + fp) > 0 else None
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TPR": tpr,
        "FDR": fdr,
    }


def evaluate_dataset(
    frame_predictions: Iterable[Tuple[int, List[Detection]]],
    ground_truth: Dict[int, List[Box]],
    iou_threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    """Агрегация TP, FP, FN по всему набору данных и расчёт итоговых метрик."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    frames_count = 0

    for frame_id, detections in frame_predictions:
        gt_boxes = ground_truth.get(frame_id, [])
        tp, fp, fn = calculate_frame_stats(detections, gt_boxes, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        frames_count += 1

    metrics = calculate_metrics(total_tp, total_fp, total_fn)
    metrics["frames"] = frames_count
    return metrics