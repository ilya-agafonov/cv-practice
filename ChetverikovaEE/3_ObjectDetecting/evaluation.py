"""
Вычисление метрик качества детектирования на размеченном наборе данных.
Метрики:
    TPR = TP / (TP + FN)  - доля верно обнаруженных объектов (полнота);
    FDR = FP / (TP + FP)  - доля ложных обнаружений среди всех детекций.
"""
import logging
from collections import defaultdict

import numpy as np

from visualization import draw_rectangles

LOGGER = logging.getLogger(__name__)


class GroundTruthBox:
    """Один объект разметки: класс и координаты прямоугольника."""

    __slots__ = ("frame_id", "class_name", "x1", "y1", "x2", "y2")

    def __init__(self, frame_id, class_name, x1, y1, x2, y2):
        self.frame_id = int(frame_id)
        self.class_name = str(class_name)
        self.x1, self.y1, self.x2, self.y2 = map(float, (x1, y1, x2, y2))

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    def __repr__(self):
        return "GroundTruthBox(frame=%d, class=%s, box=%s)" % (
            self.frame_id, self.class_name, self.box)


def load_ground_truth(path):
    """Чтение разметки из текстового файла.

    :param path: путь к файлу разметки
    :return: словарь {id кадра: [GroundTruthBox, ...]}
    """
    ground_truth = defaultdict(list)
    skipped = 0
    with open(path, "r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 6:
                skipped += 1
                LOGGER.warning("Строка %d пропущена (недостаточно полей): %s",
                               line_number, line.strip())
                continue
            try:
                frame_id = int(parts[0])
                class_name = parts[1]
                x1, y1, x2, y2 = map(float, parts[2:6])
            except ValueError:
                skipped += 1
                LOGGER.warning("Строка %d пропущена (нечисловые данные): %s",
                               line_number, line.strip())
                continue
            ground_truth[frame_id].append(GroundTruthBox(frame_id, class_name, x1, y1, x2, y2))
    if skipped:
        LOGGER.warning("Пропущено некорректных строк: %d", skipped)
    LOGGER.info("Загружена разметка: кадров %d, объектов %d",
                len(ground_truth), sum(len(v) for v in ground_truth.values()))
    return dict(ground_truth)


def iou(box_a, box_b):
    """Вычисляет метрику IoU (пересечение по объединению) двух прямоугольников."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def calculate_frame_stats(ground_truth_boxes, detections, iou_threshold=0.5):
    """Подсчёт TP, FP, FN для одного кадра по метрике IoU.

    Сопоставление жадное: детекции рассматриваются по убыванию достоверности,
    каждой назначается незанятый объект разметки с максимальным IoU
    (не ниже порога).

    :param ground_truth_boxes: список GroundTruthBox для кадра
    :param detections: список Detection для кадра
    :param iou_threshold: порог IoU при сопоставлении
    :return: (tp, fp, fn)
    """
    matched_gt = [False] * len(ground_truth_boxes)
    tp = 0
    for det in sorted(detections, key=lambda d: -d.confidence):
        best_iou, best_idx = 0.0, -1
        for idx, gt in enumerate(ground_truth_boxes):
            if matched_gt[idx]:
                continue
            value = iou(det.box, gt.box)
            if value > best_iou:
                best_iou, best_idx = value, idx
        if best_iou >= iou_threshold and best_idx >= 0:
            matched_gt[best_idx] = True
            tp += 1
    fp = len(detections) - tp
    fn = sum(1 for used in matched_gt if not used)
    return tp, fp, fn


class DatasetStats:
    """Агрегированная статистика по всему набору данных."""

    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.frames_processed = 0
        self.frames_with_gt = 0
        self.per_frame = []  # (frame_id, tp, fp, fn)

    def add_frame(self, frame_id, tp, fp, fn):
        self.frames_processed += 1
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.per_frame.append((frame_id, tp, fp, fn))
        if tp or fn:
            self.frames_with_gt += 1

    def as_dict(self):
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "frames_processed": self.frames_processed,
            "frames_with_gt": self.frames_with_gt,
        }


def evaluate_dataset(model, reader, ground_truth, iou_threshold=0.5,
                     writer=None, logger=None, max_frames=None):
    """Запуск модели на последовательности кадров и агрегация статистики
    сравнением с разметкой.

    :param model: обёртка модели
    :param reader: FrameReader источника кадров
    :param ground_truth: словарь разметки {id кадра: [GroundTruthBox]}
    :param iou_threshold: порог IoU сопоставления
    :param writer: FrameWriter для опционального сохранения визуальных результатов
    :param logger: логгер
    :param max_frames: ограничение числа кадров
    :return: DatasetStats
    """
    stats = DatasetStats()
    processed = 0

    if writer is not None:
        writer.open()

    with reader:
        for batch in reader:
            stop = False
            for frame_index, frame in batch:
                gt_boxes = ground_truth.get(frame_index, [])
                detections = model.detect(frame)
                tp, fp, fn = calculate_frame_stats(gt_boxes, detections, iou_threshold)
                stats.add_frame(frame_index, tp, fp, fn)

                if logger is not None:
                    logger.info("[frame %d] GT: %d, детекций: %d, TP=%d FP=%d FN=%d",
                                frame_index, len(gt_boxes), len(detections), tp, fp, fn)

                if writer is not None:
                    writer.write(frame_index, draw_rectangles(frame, detections))

                processed += 1
                if max_frames is not None and processed >= max_frames:
                    stop = True
                    break
            if stop:
                break

    if writer is not None:
        writer.release()
    return stats


def calculate_metrics(stats):
    """Вычисление итоговых метрик TPR и FDR по агрегированной статистике.

    :param stats: DatasetStats (или словарь с ключами tp/fp/fn)
    :return: словарь {"tpr", "fdr", "tp", "fp", "fn"}
    """
    tp, fp, fn = stats.tp, stats.fp, stats.fn
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {"tpr": tpr, "fdr": fdr, "tp": tp, "fp": fp, "fn": fn}
