from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from detectors import Detection

def load_ground_truth(path: str, target_class: str = "CAR") -> dict[int, np.ndarray]:

    gt: dict[int, list[list[float]]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                continue
            fid = int(parts[0])
            cls_name = parts[1].upper()
            if cls_name != target_class.upper():
                continue
            x1, y1, x2, y2 = map(float, parts[2:6])
            gt[fid].append([x1, y1, x2, y2])
    return {fid: np.array(boxes, dtype=np.float32) for fid, boxes in gt.items()}


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union



@dataclass
class FrameStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0


def calculate_frame_stats(preds: list[Detection],
                          gt_boxes: np.ndarray,
                          iou_threshold: float = 0.5) -> FrameStats:

    stats = FrameStats()
    if gt_boxes is None or len(gt_boxes) == 0:
        stats.fp = len(preds)
        return stats

    gt_used = [False] * len(gt_boxes)
    preds_sorted = sorted(preds, key=lambda d: d.score, reverse=True)

    for det in preds_sorted:
        pred_box = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
        best_iou = 0.0
        best_idx = -1
        for i, gt_box in enumerate(gt_boxes):
            if gt_used[i]:
                continue
            v = iou(pred_box, gt_box)
            if v > best_iou:
                best_iou = v
                best_idx = i
        if best_iou >= iou_threshold and best_idx >= 0:
            gt_used[best_idx] = True
            stats.tp += 1
        else:
            stats.fp += 1

    stats.fn = sum(1 for used in gt_used if not used)
    return stats

@dataclass
class DatasetStats:
    frames: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    per_frame: dict[int, FrameStats] = field(default_factory=dict)


def evaluate_dataset(pairs, gt: dict[int, np.ndarray],
                     iou_threshold: float = 0.5) -> DatasetStats:
    
    agg = DatasetStats()
    for fid, preds in pairs:
        gt_boxes = gt.get(fid, np.zeros((0, 4), dtype=np.float32))
        fs = calculate_frame_stats(preds, gt_boxes, iou_threshold=iou_threshold)
        agg.per_frame[fid] = fs
        agg.frames += 1
        agg.tp += fs.tp
        agg.fp += fs.fp
        agg.fn += fs.fn
    return agg

def calculate_metrics(stats: DatasetStats) -> dict:
    tpr_denom = stats.tp + stats.fn
    fdr_denom = stats.tp + stats.fp
    tpr = stats.tp / tpr_denom if tpr_denom > 0 else None
    fdr = stats.fp / fdr_denom if fdr_denom > 0 else None
    return {
        "frames": stats.frames,
        "tp": stats.tp,
        "fp": stats.fp,
        "fn": stats.fn,
        "tpr": tpr,
        "fdr": fdr,
    }