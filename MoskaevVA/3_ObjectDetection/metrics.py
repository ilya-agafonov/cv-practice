"""Валидация на разметке MOV03478."""
from collections import defaultdict
from collections.abc import Iterable
from math import isfinite
from pathlib import Path

from models import Detection

Box = tuple[float, float, float, float]


def load_ground_truth(path: Path) -> dict[int, list[Box]]:
    """Сохраняет ID кадров с автобусами, но не учитывает BUS как автомобиль."""
    truth = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for line_num, line in enumerate(file, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                number, label, left, top, right, bottom = line.split()
                frame = int(number)
                box = tuple(map(float, (left, top, right, bottom)))
                if frame < 0 or label.upper() not in ("CAR", "BUS"):
                    raise ValueError
                if not all(map(isfinite, box)) or box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{path}, строка {line_num}: ожидается ID CAR/BUS x1 y1 x2 y2") from exc
            targets = truth[frame]
            if label.upper() == "CAR":
                targets.append(box)
    if not any(truth.values()):
        raise ValueError("Разметка не содержит CAR")
    return dict(truth)


def iou(a: Box, b: Box) -> float:
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.


def calculate_frame_stats(detections: list[Detection], truth: list[Box],
                          threshold: float) -> tuple[int, int, int]:
    """Одна эталонная рамка может дать не более одного TP."""
    free = list(truth)
    for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if not free:
            break
        overlaps = [iou(det.box, box) for box in free]
        best = max(range(len(free)), key=overlaps.__getitem__)
        if overlaps[best] >= threshold:
            free.pop(best)
    tp = len(truth) - len(free)
    return tp, len(detections) - tp, len(free)


def calculate_metrics(tp: int, fp: int, fn: int) -> dict:
    return {"TP": tp, "FP": fp, "FN": fn,
            "TPR": tp / (tp + fn) if tp + fn else None,
            "FDR": fp / (tp + fp) if tp + fp else None}


def evaluate_dataset(results: Iterable, truth: dict[int, list[Box]], threshold: float) -> dict:
    """Считает общую статистику, не сохраняя изображения или все прогнозы."""
    seen = set()
    tp = fp = fn = 0
    for frame, detections in results:
        if frame in seen:
            raise ValueError(f"Повторный ID кадра {frame}")
        seen.add(frame)
        hits, false, missed = calculate_frame_stats(detections, truth.get(frame, []), threshold)
        tp += hits
        fp += false
        fn += missed
    missing = truth.keys() - seen
    if missing:
        raise ValueError(f"Отсутствуют размеченные кадры ({len(missing)}), первый ID {min(missing)}")
    return {"frames": len(seen), **calculate_metrics(tp, fp, fn)}
