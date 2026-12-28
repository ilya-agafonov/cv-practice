"""Потоковая обработка изображений и видео."""
import logging
from argparse import Namespace
from collections.abc import Iterator

import cv2

from frames import FrameReader, FrameWriter
from image_utils import read_image
from models import Detection, ModelWrapper
from visualization import draw_rectangles

Result = tuple[int, list[Detection]]


def image_inference_pipeline(args: Namespace, model: ModelWrapper) -> Iterator[Result]:
    frame = read_image(args.input)
    index = int(args.input.stem) if args.input.stem.isdecimal() else 0
    detections = model.detect(frame)
    if args.output or args.show:
        draw_rectangles(frame, detections)
    if args.output:
        FrameWriter.create(args.output, 25).write_all([[(index, frame)]])
    if args.show:
        cv2.imshow("CAR", frame)
        cv2.waitKey(0)
    yield index, detections


def video_inference_pipeline(args: Namespace, model: ModelWrapper) -> Iterator[Result]:
    """Читает данные пачками, выполняет прямой проход отдельно для каждого кадра."""
    reader = FrameReader.create(args.input, args.start)
    writer = None
    count = 0
    try:
        if args.output:
            writer = FrameWriter.create(args.output, reader.fps)
        for batch in reader.batches(args.batch):
            for position, (index, frame) in enumerate(batch):
                detections = model.detect(frame)
                if writer or args.show:
                    draw_rectangles(frame, detections)
                count += 1
                yield index, detections
                if count % 250 == 0:
                    logging.info("Обработано кадров %d", count)
                if args.show:
                    cv2.imshow("CAR", frame)
                    if cv2.waitKey(1) & 255 == 27:
                        if writer:
                            writer.write_batch(batch[:position + 1])
                        if args.mode == "validate":
                            raise InterruptedError("Валидация прервана, итоговые метрики не рассчитаны")
                        return
            if writer:
                writer.write_batch(batch)
        if count == 0:
            raise ValueError("Не удалось прочитать ни одного кадра")
    finally:
        reader.release()
        if writer:
            writer.release()
