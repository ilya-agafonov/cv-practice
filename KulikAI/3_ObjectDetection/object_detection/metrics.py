from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable

from .utils import Box, Detection


@dataclass(frozen=True)
class Stats:
    tp: int
    fp: int
    fn: int


def load_ground_truth(path: Path, target: str = "CAR") -> dict[int, list[Box]]:
    boxes = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                frame, label, left, top, right, bottom = line.split()
                frame_id = int(frame)
                box = tuple(map(float, (left, top, right, bottom)))
                if frame_id < 0 or not all(map(isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError("Invalid frame ID or box")
            except ValueError as exc:
                raise ValueError(f"Invalid annotation at {path}:{number}: {line.strip()}") from exc
            if label.upper() == target:
                boxes[frame_id].append(box)
    if not boxes:
        raise ValueError(f"No {target} annotations in {path}")
    return dict(boxes)


def intersection_over_union(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections: list[Detection], truth: list[Box], iou: float) -> Stats:
    """Greedily match each prediction to the best unused box of the target class."""
    remaining = list(truth)
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if not remaining:
            break
        overlaps = [intersection_over_union(detection.box, box) for box in remaining]
        best = max(overlaps)
        if best >= iou:
            remaining.pop(overlaps.index(best))
    matches = len(truth) - len(remaining)
    return Stats(matches, len(detections) - matches, len(remaining))


def evaluate_dataset(frames: Iterable[Stats]) -> Stats:
    tp = fp = fn = 0
    for stats in frames:
        tp += stats.tp
        fp += stats.fp
        fn += stats.fn
    return Stats(tp, fp, fn)


def calculate_metrics(stats: Stats) -> tuple[float, float]:
    total = stats.tp + stats.fn
    predicted = stats.tp + stats.fp
    tpr = stats.tp / total if total else 0.0
    fdr = stats.fp / predicted if predicted else 0.0
    return tpr, fdr
