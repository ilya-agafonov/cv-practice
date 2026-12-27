import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from models import Box, Detection


@dataclass
class Stats:
    tp: int = 0
    fp: int = 0
    fn: int = 0


def load_ground_truth(path: Path) -> dict[int, list[Box]]:
    ground_truth: dict[int, list[Box]] = {}
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            fields = line.split()
            if not fields:
                continue
            try:
                frame, label, *coordinates = fields
                frame_id = int(frame)
                x1, y1, x2, y2 = map(float, coordinates)
                box = (x1, y1, x2, y2)
                if frame_id < 0 or not all(map(math.isfinite, box)) or x1 >= x2 or y1 >= y2:
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"Invalid annotation at {path}:{number}") from error
            if label.casefold() == "car":
                ground_truth.setdefault(frame_id, []).append(box)
    return ground_truth


def intersection_over_union(first: Box, second: Box) -> float:
    x1, y1, x2, y2 = first
    other_x1, other_y1, other_x2, other_y2 = second
    width = min(x2, other_x2) - max(x1, other_x1)
    height = min(y2, other_y2) - max(y1, other_y1)
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    first_area = (x2 - x1) * (y2 - y1)
    second_area = (other_x2 - other_x1) * (other_y2 - other_y1)
    return intersection / (first_area + second_area - intersection)


def calculate_frame_stats(detections: list[Detection], boxes: list[Box], iou_threshold: float) -> Stats:
    unmatched = list(boxes)
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if not unmatched:
            break
        overlaps = [intersection_over_union(detection.box, box) for box in unmatched]
        best_iou = max(overlaps)
        if best_iou >= iou_threshold:
            unmatched.pop(overlaps.index(best_iou))

    matches = len(boxes) - len(unmatched)
    return Stats(tp=matches, fp=len(detections) - matches, fn=len(unmatched))


def evaluate_dataset(
    predictions: Iterable[tuple[int, list[Detection]]],
    ground_truth: dict[int, list[Box]],
    iou_threshold: float,
) -> Stats:
    total = Stats()
    seen = set()
    for frame_id, detections in predictions:
        if frame_id in seen:
            raise ValueError(f"Duplicate frame ID: {frame_id}")
        seen.add(frame_id)
        frame_stats = calculate_frame_stats(detections, ground_truth.get(frame_id, []), iou_threshold)
        total.tp += frame_stats.tp
        total.fp += frame_stats.fp
        total.fn += frame_stats.fn

    missing = ground_truth.keys() - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} annotated frames, starting at ID {min(missing)}")
    if not seen:
        raise ValueError("No frames to evaluate")
    return total


def calculate_metrics(stats: Stats) -> tuple[float, float]:
    targets = stats.tp + stats.fn
    detections = stats.tp + stats.fp
    tpr = stats.tp / targets if targets else 0.0
    fdr = stats.fp / detections if detections else 0.0
    return tpr, fdr
