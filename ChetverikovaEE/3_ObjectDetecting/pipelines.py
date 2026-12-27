"""
Пайплайны инференса моделей детектирования:
обработка одного изображения и последовательная обработка видео
или последовательности кадров.
"""
from visualization import draw_rectangles


def image_inference_pipeline(model, image, logger=None):
    """Обработка одного изображения: чтение, инференс, получение прямоугольников.

    :param model: обёртка модели (ModelWrapper)
    :param image: кадр BGR (H, W, 3)
    :param logger: логгер
    :return: список Detection
    """
    detections = model.detect(image)
    if logger is not None:
        logger.info("Обнаружено объектов: %d", len(detections))
        for det in detections:
            logger.info("  %s: %.3f, box=(%.0f, %.0f, %.0f, %.0f)",
                        det.class_name, det.confidence, det.x1, det.y1, det.x2, det.y2)
    return detections


def video_inference_pipeline(model, reader, writer=None, logger=None,
                             progress_every=50, max_frames=None):
    """Обработка видео или последовательности кадров: последовательный инференс
    для каждого кадра из батчей FrameReader.

    :param model: обёртка модели
    :param reader: FrameReader (открытый или готовый к открытию)
    :param writer: FrameWriter для сохранения визуальных результатов (опционально)
    :param logger: логгер (опционально)
    :param progress_every: период вывода прогресса в кадрах
    :param max_frames: ограничение числа обрабатываемых кадров (опционально)
    :return: словарь {номер кадра: [Detection, ...]}
    """
    results = {}
    processed = 0
    writer.open() if writer is not None else None

    with reader:
        for batch in reader:
            for frame_index, frame in batch:
                detections = model.detect(frame)
                results[frame_index] = detections

                if writer is not None:
                    writer.write(frame_index, draw_rectangles(frame, detections))

                if logger is not None:
                    logger.info("[frame %d] объектов: %d", frame_index, len(detections))
                    for det in detections:
                        logger.info("    %s: %.3f, box=(%.0f, %.0f, %.0f, %.0f)",
                                    det.class_name, det.confidence,
                                    det.x1, det.y1, det.x2, det.y2)

                processed += 1
                if max_frames is not None and processed >= max_frames:
                    break
            if max_frames is not None and processed >= max_frames:
                break

            if logger is not None and progress_every and processed % progress_every < len(batch):
                logger.info("обработано кадров: %d", processed)

    if writer is not None:
        writer.release()
    return results
