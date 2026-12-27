import logging
from collections.abc import Iterator
from itertools import chain
from math import ceil, floor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from frames import Frame, FrameReader, FrameWriter
from image_io import read_image
from models import Detection, ModelWrapper


class PreviewStopped(Exception):
    """The user stopped playback before the end of the sequence."""


def show_frame(image: np.ndarray, delay_ms: int = 0) -> bool:
    title = "Car detection"
    cv2.imshow(title, image)
    key = cv2.waitKey(delay_ms)
    if key in (27, ord("q"), ord("Q")):
        return False
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        # On Windows the close button destroys the window before the property check.
        return False


def draw_rectangles(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = image.copy()
    width = image.shape[1]
    color = (40, 170, 45)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        left, top = floor(x1), floor(y1)
        cv2.rectangle(result, (left, top), (ceil(x2) - 1, ceil(y2) - 1), color, 2)

        text = f"{detection.class_name} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, font, 0.5, 1)
        label_height = text_height + baseline + 4
        x = max(0, min(left, width - text_width - 5))
        y = top - label_height if top >= label_height else top
        cv2.rectangle(result, (x, y), (x + text_width + 4, y + label_height), color, cv2.FILLED)
        cv2.putText(result, text, (x + 2, y + text_height + 2), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def detect(image: np.ndarray, model: ModelWrapper) -> list[Detection]:
    model.set_input(image)
    return model.process_output(model.inference())


def image_inference_pipeline(
    path: Path, model: ModelWrapper, frame_id: int = 0,
) -> tuple[Frame, list[Detection]]:
    image = read_image(path)
    return Frame(frame_id, image, path.name), detect(image, model)


def video_inference_pipeline(
    reader: FrameReader,
    model: ModelWrapper,
    batch_size: int,
    writer: FrameWriter | None = None,
    show: bool = False,
) -> Iterator[tuple[Frame, list[Detection]]]:
    frames = reader if show else chain.from_iterable(reader.batches(batch_size))
    processed = 0
    playing = True
    frame_start = perf_counter()
    for processed, frame in enumerate(frames, start=1):
        detections = detect(frame.image, model)
        if show or writer is not None:
            annotated = draw_rectangles(frame.image, detections)
            if show:
                remaining = 1 / reader.fps - (perf_counter() - frame_start)
                playing = show_frame(annotated, max(1, round(remaining * 1000)))
                frame_start = perf_counter()
            if writer is not None:
                writer.write(Frame(frame.id, annotated, frame.name))

        yield frame, detections
        if not playing:
            raise PreviewStopped
        if processed % 250 == 0:
            logging.info("Processed %d frames", processed)
    logging.info("Finished processing %d frames", processed)
