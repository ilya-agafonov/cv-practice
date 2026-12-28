from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from image_utils import Detection

Box = tuple[float, float, float, float]


# Читает разметку MOV03478 и оставляет только car
def load_ground_truth(path: str | Path, target: str = "CAR") -> dict[int, list[Box]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл разметки не найден: {path}")

    target = target.upper()
    annotations: dict[int, list[Box]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(
                    f"Некорректная строка {line_number} в разметке: ожидалось 6 полей, получено {len(parts)}"
                )
            try:
                frame_id = int(parts[0])
                x1, y1, x2, y2 = (float(value) for value in parts[2:6])
            except ValueError as error:
                raise ValueError(f"Некорректные числа в строке {line_number} разметки") from error
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Вырожденный прямоугольник в строке {line_number} разметки")
            if parts[1].upper() == target:
                annotations.setdefault(frame_id, []).append((x1, y1, x2, y2))

    if not annotations:
        raise ValueError(f"В разметке {path} не найдено ни одной рамки класса {target}")
    return annotations


# Считает IoU одной рамки со всеми GT-рамками кадра.
def _calculate_iou(box: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(targets) == 0:
        return np.zeros(0, dtype=np.float32)
    left_top = np.maximum(box[:2], targets[:, :2])
    right_bottom = np.minimum(box[2:], targets[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    union = area + areas - intersection
    return np.divide(
        intersection, union, out=np.zeros_like(intersection, dtype=np.float32), where=union > 0
    )


# Считает TP, FP и FN для одного кадра жадным сопоставлением по IoU
def calculate_frame_stats(
    predictions: Iterable[Detection],
    ground_truth: Iterable[Box],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("Порог IoU должен быть в интервале (0, 1]")

    targets = np.asarray(list(ground_truth), dtype=np.float32).reshape(-1, 4)
    matched = np.zeros(len(targets), dtype=bool)
    tp = 0
    fp = 0
    for detection in sorted(predictions, key=lambda item: item.confidence, reverse=True):
        overlaps = _calculate_iou(np.asarray(detection.box, dtype=np.float32), targets)
        overlaps[matched] = -1.0
        if len(overlaps) > 0 and overlaps.max() >= iou_threshold:
            matched[int(overlaps.argmax())] = True
            tp += 1
        else:
            fp += 1
    fn = int((~matched).sum())
    return tp, fp, fn


#суммирует TP, FP и FN по всем обработанным кадрам
def evaluate_dataset(
    results: Iterable[tuple[int, list[Detection]]],
    ground_truth: Mapping[int, list[Box]],
    iou_threshold: float = 0.5,
) -> dict[str, int]:
    total_tp = total_fp = total_fn = frames = 0
    for frame_id, predictions in results:
        tp, fp, fn = calculate_frame_stats(
            predictions, ground_truth.get(int(frame_id), []), iou_threshold
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn
        frames += 1
    return {"frames": frames, "tp": total_tp, "fp": total_fp, "fn": total_fn}


# Вычисляет TPR (полноту) и FDR (долю ложных обнаружений).
def calculate_metrics(stats: Mapping[str, int]) -> tuple[float, float]:
    tp = int(stats["tp"])
    fp = int(stats["fp"])
    fn = int(stats["fn"])
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return tpr, fdr
