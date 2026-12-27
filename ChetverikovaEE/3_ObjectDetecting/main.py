"""
Детектирование объектов на изображениях
с использованием библиотеки OpenCV.
"""
import json
import logging
import sys

import cv2

import cli_argument_parser as cli
from evaluation import calculate_metrics, evaluate_dataset, load_ground_truth
from frame_reader import create_frame_reader
from frame_writer import create_frame_writer
from frame_writer import VideoFrameWriter
from image_utils import read_image
from model_wrapper import create_model
from pipelines import image_inference_pipeline, video_inference_pipeline
from visualization import draw_rectangles


def setup_logging(log_file=None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def run_image_mode(args, model, logger):
    """Тестовый режим: обработка одиночного изображения."""
    logger.info("Тестовый режим (image): %s", args.image)
    image = read_image(args.image)
    detections = image_inference_pipeline(model, image, logger)

    if args.save_dir or args.save_video:
        annotated = draw_rectangles(image, detections)
        if args.save_video:
            writer = VideoFrameWriter(args.save_video, fps=25.0,
                                      frame_size=(image.shape[1], image.shape[0]))
            writer.write(0, annotated)
            writer.release()
            logger.info("Результат сохранён в видео: %s", args.save_video)
        else:
            import os
            from frame_writer import DirectoryFrameWriter
            writer = DirectoryFrameWriter(args.save_dir)
            writer.open()
            writer.write(0, annotated)
            writer.release()
            logger.info("Результат сохранён в директорию: %s", args.save_dir)

    if args.show and detections:
        cv2.imshow("detections", draw_rectangles(image, detections))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_video_mode(args, model, logger):
    """Тестовый режим: обработка видео или директории с кадрами."""
    source = args.video if args.video else args.dir
    logger.info("Тестовый режим (video): %s", source)

    reader = create_frame_reader(source, args.batch_size)
    writer = None
    if args.save_video:
        probe = create_frame_reader(source, 1)
        with probe:
            first_batch = probe.read_batch()
        if not first_batch:
            raise ValueError("Источник не содержит кадров: %s" % source)
        frame = first_batch[0][1]
        fps = getattr(probe, "fps", 25.0) or 25.0
        writer = create_frame_writer(args.save_video, fps=fps,
                                     frame_size=(frame.shape[1], frame.shape[0]))
    elif args.save_dir:
        writer = create_frame_writer(args.save_dir)

    results = video_inference_pipeline(model, reader, writer,
                                       logger=logger, max_frames=args.max_frames)

    total = sum(len(d) for d in results.values())
    logger.info("Обработка завершена: кадров %d, объектов обнаружено %d",
                len(results), total)
    if args.show and results:
        source_reader = create_frame_reader(source, args.batch_size)
        with source_reader:
            for batch in source_reader:
                last_index, last_frame = batch[-1]
        cv2.imshow("detections", draw_rectangles(last_frame, results.get(last_index, [])))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_validation_mode(args, model, logger):
    """Валидационный режим: вычисление метрик TPR и FDR по разметке."""
    source = args.video if args.video else args.dir
    logger.info("Валидационный режим: %s", source)
    logger.info("Разметка: %s (целевой класс: %s)",
                args.ground_truth, ",".join(args.target_classes) or "все")

    ground_truth = load_ground_truth(args.ground_truth)
    reader = create_frame_reader(source, args.batch_size)

    writer = None
    if args.save_video:
        probe = create_frame_reader(source, 1)
        with probe:
            first_batch = probe.read_batch()
        frame = first_batch[0][1]
        fps = getattr(probe, "fps", 25.0) or 25.0
        writer = create_frame_writer(args.save_video, fps=fps,
                                     frame_size=(frame.shape[1], frame.shape[0]))
    elif args.save_dir:
        writer = create_frame_writer(args.save_dir)

    stats = evaluate_dataset(model, reader, ground_truth,
                             iou_threshold=args.iou_threshold,
                             writer=writer, logger=logger,
                             max_frames=args.max_frames)

    metrics = calculate_metrics(stats)
    logger.info("=" * 60)
    logger.info("Итоги валидации: кадров %d, TP=%d, FP=%d, FN=%d",
                stats.frames_processed, metrics["tp"], metrics["fp"], metrics["fn"])
    logger.info("TPR = %.4f", metrics["tpr"])
    logger.info("FDR = %.4f", metrics["fdr"])

    if args.metrics_file:
        payload = {
            "model": args.model,
            "source": source,
            "ground_truth": args.ground_truth,
            "conf_threshold": args.conf_threshold,
            "nms_threshold": args.nms_threshold,
            "iou_threshold": args.iou_threshold,
            "metrics": metrics,
            "frames_processed": stats.frames_processed,
        }
        with open(args.metrics_file, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
        logger.info("Метрики сохранены: %s", args.metrics_file)
    return 0


def main(argv=None):
    """Разбор аргументов, проверка режима запуска и
    интеграция всех компонентов пайплайна с обработкой ошибок."""
    try:
        args = cli.parse_arguments(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (1 if exc.code else 2)
        return code
    setup_logging(args.log_file)
    logger = logging.getLogger(__name__)
    logger.info("Модель: %s (%s), порог достоверности %.2f",
                args.model, args.model_path, args.conf_threshold)

    try:
        model = create_model(args)
    except Exception as exc:
        logger.error("Не удалось загрузить модель: %s", exc)
        return 1

    try:
        if args.mode == cli.MODE_IMAGE:
            return run_image_mode(args, model, logger)
        if args.mode == cli.MODE_VIDEO:
            return run_video_mode(args, model, logger)
        if args.mode == cli.MODE_VALIDATION:
            return run_validation_mode(args, model, logger)
        logger.error("Неизвестный режим: %s", args.mode)
        return 1
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")
        return 130
    except Exception:
        logger.exception("Ошибка выполнения")
        return 1


if __name__ == "__main__":
    sys.exit(main())
