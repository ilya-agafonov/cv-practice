"""
Пайплайны инференса для одиночного изображения и последовательности кадров / видео.
"""

import logging
import os
import time

import cv2

from image_utils import read_image, to_system_path
from visualization import draw_rectangles

logger = logging.getLogger("detector")


def image_inference_pipeline(detector, image_path, output_path=None):
    image = read_image(image_path)
    detections = detector.detect(image)

    if output_path is not None:
        parent = os.path.dirname(os.path.abspath(output_path))
        if len(parent) > 0:
            os.makedirs(to_system_path(parent), exist_ok=True)
        drawn = draw_rectangles(image, detections)
        ext = os.path.splitext(output_path)[1].lower()
        if len(ext) == 0:
            ext = ".jpg"
        ok, encoded = cv2.imencode(ext, drawn)
        if not ok:
            raise ValueError(f"Не удалось закодировать изображение: {output_path}")
        encoded.tofile(to_system_path(output_path))
        logger.info("Результат сохранен в файл: %s", output_path)

    return detections


def video_inference_pipeline(detector, reader, writer=None, target_class=None):
    predictions_by_frame = {}
    frame_ids = []
    total_frames = 0
    total_detections = 0
    next_log_frame = 100
    start_time = time.time()

    target_lower = target_class.lower() if target_class is not None else None

    for batch in reader.iter_batches():
        drawn_batch = []
        for frame_id, frame in batch:
            detections = detector.detect(frame)
            if target_lower is not None:
                detections = [
                    det for det in detections if det.class_name.lower() == target_lower
                ]

            predictions_by_frame[frame_id] = detections
            frame_ids.append(frame_id)
            total_frames += 1
            total_detections += len(detections)

            if writer is not None:
                drawn = draw_rectangles(frame, detections)
                drawn_batch.append((frame_id, drawn))

        if writer is not None and len(drawn_batch) > 0:
            writer.write_batch(drawn_batch)

        if total_frames >= next_log_frame:
            elapsed_now = time.time() - start_time
            fps_now = float(total_frames) / elapsed_now if elapsed_now > 0.0 else 0.0
            logger.info(
                "Обработано кадров: %d | детекций: %d | %.2f FPS",
                total_frames,
                total_detections,
                fps_now,
            )
            while next_log_frame <= total_frames:
                next_log_frame += 100

    elapsed_sec = time.time() - start_time
    return {
        "predictions_by_frame": predictions_by_frame,
        "frame_ids": frame_ids,
        "total_frames": total_frames,
        "total_detections": total_detections,
        "elapsed_sec": elapsed_sec,
    }
