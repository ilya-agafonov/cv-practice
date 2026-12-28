from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np

from src.detectors import Detection, ModelWrapper
from src.io_utils import FrameReader, read_image


def image_inference_pipeline(
    image_path: str | Path,
    detector: ModelWrapper,
) -> Tuple[np.ndarray, List[Detection]]:
    """Пайплайн обработки одного изображения: чтение -> препроцессинг -> инференс -> постобработка."""
    frame = read_image(image_path)
    detector.set_input(frame)
    raw_output = detector.inference()
    detections = detector.process_output(raw_output)
    return frame, detections


def video_inference_pipeline(
    reader: FrameReader,
    detector: ModelWrapper,
) -> Iterator[Tuple[int, np.ndarray, List[Detection]]]:
    """Пайплайн обработки видео или директории с кадрами (чтение пачками, инференс покадрово)."""
    for batch in reader:
        for frame_id, frame in batch:
            detector.set_input(frame)
            raw_output = detector.inference()
            detections = detector.process_output(raw_output)
            yield frame_id, frame, detections