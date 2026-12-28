from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from frames import FrameReader
from image_utils import Detection, read_image
from models import ModelWrapper


# Читает одно изображение и возвращает кадр с результатами детектирования
def image_inference_pipeline(
    image_path: str | Path,
    model: ModelWrapper,
) -> tuple[np.ndarray, list[Detection]]:
    frame = read_image(image_path)
    detections = model.detect(frame)
    return frame, detections


# Последовательно детектирует объекты на кадрах, читая их пачками
def video_inference_pipeline(
    reader: FrameReader,
    model: ModelWrapper,
    batch_size: int = 8,
) -> Iterator[tuple[int, np.ndarray, list[Detection]]]:
    for batch in reader.batches(batch_size):
        for frame_id, frame in batch:
            detections = model.detect(frame)
            yield frame_id, frame, detections
