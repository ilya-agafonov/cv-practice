"""
Три режима: image, video, validate.
"""

import argparse
import logging
import os
import sys

import cv2

from detectors import ModelWrapper
from frame_io import FrameReader, FrameWriter, VIDEO_EXTENSIONS
from image_utils import IMAGE_EXTENSIONS, to_system_path
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from pipelines import image_inference_pipeline, video_inference_pipeline

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

logger = logging.getLogger("detector")


def cli_argument_parser():
    parser = argparse.ArgumentParser(
        description="Детектирование объектов на изображениях и видео с использованием OpenCV DNN"
    )
    parser.add_argument(
        "--mode",
        "-m",
        required=True,
        choices=["image", "video", "validate"],
        help="Режим работы: image, video или validate",
    )
    parser.add_argument(
        "--model",
        default="yolov8s",
        choices=ModelWrapper.available_names(),
        help="Архитектура модели детектирования",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Путь к ONNX-файлу весов модели",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="Путь к текстовому файлу со списком классов",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Путь к изображению, директории с кадрами или видеофайлу",
    )
    parser.add_argument(
        "--annotations",
        default=None,
        help="Путь к файлу разметки (обязателен для режима validate)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Путь для сохранения результата (файл изображения, директория или видеофайл)",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Порог достоверности предсказаний (по умолчанию 0.25)",
    )
    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.45,
        help="Порог IoU для подавления немаксимумов (по умолчанию 0.45)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Порог IoU для оценки качества при валидации (по умолчанию 0.5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Размер пачки кадров (по умолчанию 16)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Ограничение числа обрабатываемых кадров",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Уровень логирования",
    )
    return parser.parse_args()


def resolve_default_paths(args):
    if args.weights is None:
        args.weights = os.path.join(MODELS_DIR, f"{args.model}.onnx")
    if args.classes is None:
        if args.model in ("ssd300_vgg16", "retinanet_resnet50_fpn_v2"):
            args.classes = os.path.join(MODELS_DIR, "coco_91_classes.txt")
        else:
            args.classes = os.path.join(MODELS_DIR, "coco_classes.txt")


def validate_args(args):
    for name, value in (
        ("--conf-threshold", args.conf_threshold),
        ("--nms-threshold", args.nms_threshold),
        ("--iou-threshold", args.iou_threshold),
    ):
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"Параметр {name} должен лежать в (0.0, 1.0], получено {value}")

    if args.batch_size < 1:
        raise ValueError(f"Параметр --batch-size должен быть >= 1, получено {args.batch_size}")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError(f"Параметр --max-frames должен быть >= 1, получено {args.max_frames}")

    if not os.path.isfile(to_system_path(args.weights)):
        raise FileNotFoundError(f"Файл весов не найден: {args.weights}")
    if not os.path.isfile(to_system_path(args.classes)):
        raise FileNotFoundError(f"Файл классов не найден: {args.classes}")

    system_input = to_system_path(args.input)
    if args.mode == "image":
        if os.path.isdir(system_input):
            raise ValueError(f"В режиме image ожидается файл изображения, получена директория: {args.input}")
        if not os.path.isfile(system_input):
            raise FileNotFoundError(f"Входное изображение не найдено: {args.input}")
        ext = os.path.splitext(args.input)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            raise ValueError(f"В режиме image ожидается файл изображения, получено: {args.input}")
    else:
        is_dir = os.path.isdir(system_input)
        is_file = os.path.isfile(system_input)
        if not is_dir and not is_file:
            raise FileNotFoundError(f"Входной путь не найден: {args.input}")
        if is_file:
            ext = os.path.splitext(args.input)[1].lower()
            if ext not in VIDEO_EXTENSIONS:
                raise ValueError(
                    f"В режиме {args.mode} ожидается директория или видеофайл, получено: {args.input}"
                )

    if args.mode == "validate":
        if args.annotations is None:
            raise ValueError("Для режима validate требуется указать --annotations")
        if not os.path.isfile(to_system_path(args.annotations)):
            raise FileNotFoundError(f"Файл разметки не найден: {args.annotations}")


def _setup_logging(level_name):
    logging.basicConfig(
        level=getattr(logging, level_name),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Пайплайны режимов работы
# ---------------------------------------------------------------------------

def _run_image_mode(detector, args):
    detections = image_inference_pipeline(detector, args.input, output_path=args.output)
    logger.info("Найдено объектов: %d", len(detections))
    for idx, det in enumerate(detections, start=1):
        logger.info(
            "  #%d: %s | conf=%.4f | box=(%d, %d, %d, %d)",
            idx,
            det.class_name,
            det.confidence,
            det.x1,
            det.y1,
            det.x2,
            det.y2,
        )


def _run_video_mode(detector, args, target_class=None):
    reader = FrameReader.create(
        args.input,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
    )
    writer = None
    try:
        if args.output is not None:
            writer = FrameWriter.create(
                args.output,
                fps=reader.fps,
                frame_size=reader.frame_size,
            )
        result = video_inference_pipeline(
            detector,
            reader,
            writer=writer,
            target_class=target_class,
        )
    finally:
        reader.release()
        if writer is not None:
            writer.release()

    elapsed = result["elapsed_sec"]
    fps = float(result["total_frames"]) / elapsed if elapsed > 0.0 else 0.0
    logger.info(
        "Готово: кадров=%d, детекций=%d, время=%.2f с (%.2f FPS)",
        result["total_frames"],
        result["total_detections"],
        elapsed,
        fps,
    )
    return result


def main(argv=None):
    if argv is not None:
        old_argv = sys.argv
        sys.argv = [old_argv[0]] + list(argv)
        try:
            args = cli_argument_parser()
        finally:
            sys.argv = old_argv
    else:
        args = cli_argument_parser()

    _setup_logging(args.log_level)

    try:
        resolve_default_paths(args)
        validate_args(args)

        logger.info(
            "Загрузка модели %s (weights=%s, conf=%.2f, nms=%.2f)",
            args.model,
            args.weights,
            args.conf_threshold,
            args.nms_threshold,
        )
        detector = ModelWrapper.create(
            args.model,
            args.weights,
            args.classes,
            conf_threshold=args.conf_threshold,
            nms_threshold=args.nms_threshold,
        )

        if args.mode == "image":
            _run_image_mode(detector, args)
        elif args.mode == "video":
            _run_video_mode(detector, args)
        elif args.mode == "validate":
            ground_truth = load_ground_truth(args.annotations, target_class="CAR")
            result = _run_video_mode(detector, args, target_class="car")
            tp, fp, fn = evaluate_dataset(
                result["predictions_by_frame"],
                ground_truth,
                result["frame_ids"],
                iou_threshold=args.iou_threshold,
            )
            metrics = calculate_metrics(tp, fp, fn)
            logger.info(
                "Результаты валидации (IoU>=%.2f): TP=%d, FP=%d, FN=%d, TPR=%.4f, FDR=%.4f",
                args.iou_threshold,
                metrics["tp"],
                metrics["fp"],
                metrics["fn"],
                metrics["tpr"],
                metrics["fdr"],
            )
    except (FileNotFoundError, ValueError, RuntimeError, cv2.error) as error:
        logger.error("Ошибка выполнения: %s", error)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
