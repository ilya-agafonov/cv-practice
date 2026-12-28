import cv2

from evaluation import calculate_frame_stats, calculate_metrics

def draw_rectangles(image, detections):
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            result,
            label,
            (x1, max(y1 - 8, 20)), # левый нижний угол текста
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, # масштаб шрифта
            (40, 220, 40), # зеленый цвет текста
            2, # толщина линии текста
            cv2.LINE_AA, # сглаживание текста
        )
    return result


def image_inference_pipeline(model, frame, writer=None, frame_index: int = 0):
    """Обработка одного изображения: инференс и получение окаймляющих прямоугольников."""
    detections = model.detect(frame)

    if writer is not None:
        writer.write(draw_rectangles(frame, detections), frame_index)
        writer.release()

    return detections


def video_inference_pipeline(
    model,
    reader,
    writer=None,
    max_frames=None,
    progress_every: int = 50, # каждые N кадров выводить прогресс
):
    """Обработка видео или последовательности кадров: последовательный инференс."""
    results = {} # словарь для хранения результатов детекции по кадрам
    processed = 0 # счетчик обработанных кадров

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break

            frame = reader.read_frame()
            if frame is None:
                break

            detections = model.detect(frame)
            results[processed] = detections

            if writer is not None:
                writer.write(draw_rectangles(frame, detections), processed)

            if progress_every and processed % progress_every == 0:
                print(f"[frame {processed}] найдено объектов: {len(detections)}")

            processed += 1
    finally:
        if hasattr(reader, "release"): # если объект reader имеет метод release, то вызываем его
            reader.release()
        if writer is not None: # тоже самое для объекта writer`а
            writer.release()

    return results


def validation_pipeline(
    model,
    reader,
    ground_truth: dict,
    iou_threshold: float = 0.5,
    writer=None,
    max_frames=None,
    progress_every: int = 100,
) -> tuple[int, dict]:
    """ Пайплайн валидации.

    Args:
        model (_type_): объект наследник ModelWrapper (Yolo26, Yolo11, RtDetr)
        reader (_type_): объект наследник FrameReader (ImageReader, VideoReader, ImageSequenceReader)
        ground_truth (dict): словарь с разметкой по кадрам, ключ - номер кадра, значение - список рамок (x1, y1, x2, y2)
        iou_threshold (float, optional): порог для валидации IoU. Defaults to 0.5.
        writer (_type_, optional): объект для записи результатов. Defaults to None.
        max_frames (_type_, optional): максимальное количество обрабатываемых кадров. Defaults to None.
        progress_every (int, optional): частота вывода прогресса. Defaults to 100.

    Returns:
        tuple[int, dict]: _description_
    """
    total_tp = total_fp = total_fn = 0
    processed = 0

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break

            frame = reader.read_frame()
            if frame is None:
                break

            detections = model.detect(frame)
            gt_boxes = ground_truth.get(processed, [])
            tp, fp, fn = calculate_frame_stats(gt_boxes, detections, iou_threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            if progress_every and processed % progress_every == 0:
                print(f"[frame {processed}] GT={len(gt_boxes)} det={len(detections)} TP={tp} FP={fp} FN={fn}")

            if writer is not None:
                writer.write(draw_rectangles(frame, detections), processed)

            processed += 1
    finally:
        if hasattr(reader, "release"):
            reader.release()
        if writer is not None:
            writer.release()

    metrics = calculate_metrics(total_tp, total_fp, total_fn)
    return processed, metrics