from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from frames import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, FrameReader, FrameWriter
from image_utils import Detection, read_classnames, save_image
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from models import MODELS
from pipelines import image_inference_pipeline, video_inference_pipeline
from visualization import draw_rectangles

ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSES = ROOT / "models" / "coco.names"
DEFAULT_MODEL = "yolo11s"


# Проверяет аргумент как число в интервале (0, 1].
def probability(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"ожидалось число в интервале (0, 1], получено {value!r}") from error
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError(f"ожидалось значение в интервале (0, 1], получено {value!r}")
    return number


# Проверяет аргумент как неотрицательное целое число.
def non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"ожидалось целое неотрицательное число, получено {value!r}") from error
    if number < 0:
        raise argparse.ArgumentTypeError(f"ожидалось неотрицательное число, получено {value!r}")
    return number


# Проверяет аргумент как положительное целое число.
def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"ожидалось положительное целое число, получено {value!r}") from error
    if number < 1:
        raise argparse.ArgumentTypeError(f"ожидалось положительное число, получено {value!r}")
    return number


def cli_argument_parser(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Детектирование автомобилей (CAR) на изображениях и видео с помощью OpenCV DNN."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", type=Path, required=True, help="Изображение, видеофайл или директория с кадрами")
    common.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=DEFAULT_MODEL,
        help=f"Архитектура ONNX-модели (по умолчанию: {DEFAULT_MODEL})",
    )
    common.add_argument("--weights", type=Path, default=None, help="Путь к файлу весов ONNX")
    common.add_argument(
        "--classes",
        type=Path,
        default=DEFAULT_CLASSES,
        help="Файл с именами классов (по одному на строку)",
    )
    common.add_argument(
        "--confidence",
        type=probability,
        default=0.25,
        help="Минимальная уверенность детекции CAR (0, 1], по умолчанию 0.25",
    )
    common.add_argument(
        "--nms",
        type=probability,
        default=0.45,
        help="Порог IoU для подавления пересекающихся рамок (0, 1], по умолчанию 0.45",
    )
    common.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Путь для сохранения размеченного изображения, видео или директории с кадрами",
    )

    stream = argparse.ArgumentParser(add_help=False)
    stream.add_argument(
        "--batch-size",
        type=positive_int,
        default=8,
        help="Размер пачки кадров для чтения и записи (по умолчанию 8)",
    )
    stream.add_argument(
        "--start",
        type=non_negative_int,
        default=0,
        help="Номер первого обрабатываемого кадра (по умолчанию 0)",
    )
    stream.add_argument(
        "--max-frames",
        type=positive_int,
        default=None,
        help="Максимальное количество обрабатываемых кадров (по умолчанию все)",
    )

    subparsers.add_parser(
        "image",
        parents=[common],
        help="Детектирование на одном изображении (тестовый режим)",
    )
    subparsers.add_parser(
        "video",
        parents=[common, stream],
        help="Детектирование на видео или директории с кадрами (тестовый режим)",
    )
    validate = subparsers.add_parser(
        "validate",
        parents=[common, stream],
        help="Валидация на размеченной последовательности кадров",
    )
    validate.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Файл разметки в формате MOV03478 (<id> <класс> <x1> <y1> <x2> <y2>)",
    )
    validate.add_argument(
        "--iou",
        type=probability,
        default=0.5,
        help="Порог IoU для сопоставления предсказания с разметкой (по умолчанию 0.5)",
    )

    args = parser.parse_args(argv)
    if args.weights is None:
        args.weights = ROOT / "models" / f"{args.model}.onnx"

    if not args.input.exists():
        parser.error(f"входной путь не найден: {args.input}")
    if not args.weights.is_file():
        parser.error(f"файл весов не найден: {args.weights} (см. README)")
    if not args.classes.is_file():
        parser.error(f"файл с именами классов не найден: {args.classes}")
    if args.mode == "image":
        if not args.input.is_file() or args.input.suffix.lower() not in IMAGE_EXTENSIONS:
            parser.error("для режима image ожидается файл изображения (.jpg, .png, .bmp и т.п.)")
    else:
        if args.input.is_file() and args.input.suffix.lower() not in VIDEO_EXTENSIONS:
            parser.error("для режима video/validate ожидается видеофайл или директория с кадрами")
        if args.mode == "validate" and not args.annotations.is_file():
            parser.error(f"файл разметки не найден: {args.annotations}")
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error("путь --output не должен совпадать с --input")

    return args


# Определяет путь сохранения изображения: файл или директория с исходным именем.
def _resolve_image_output(output: Path, input_path: Path) -> Path:
    if (output.exists() and output.is_dir()) or output.suffix.lower() not in IMAGE_EXTENSIONS:
        return output / input_path.name
    return output


# Печатает найденные рамки CAR с уверенностью и координатами.
def _print_detections(frame_id: int | str, detections: list[Detection]) -> None:
    title = f"Кадр {frame_id:06d}" if isinstance(frame_id, int) else str(frame_id)
    print(f"{title}: найдено CAR — {len(detections)}")
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        print(
            f"  {detection.label} {detection.confidence:.3f} "
            f"[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]"
        )


# Обрабатывает видео или директорию кадров в тестовом либо валидационном режиме.
def _process_video_or_validation(args: argparse.Namespace, model) -> None:
    truth = load_ground_truth(args.annotations) if args.mode == "validate" else None
    reader = FrameReader.create(args.input, start=args.start, max_frames=args.max_frames)
    writer = FrameWriter.create(args.output, fps=reader.fps) if args.output is not None else None
    pending = []
    processed = 0

    # Дописывает накопленную пачку кадров в writer
    def flush_pending() -> None:
        nonlocal pending
        if writer is not None and pending:
            batch = pending
            pending = []
            writer.write_batch(batch)

    try:
        stream = video_inference_pipeline(reader, model, args.batch_size)

        def results():
            nonlocal processed
            for frame_id, frame, detections in stream:
                processed += 1
                if args.mode == "video":
                    _print_detections(frame_id, detections)
                if writer is not None:
                    pending.append((frame_id, draw_rectangles(frame, detections)))
                    if len(pending) >= args.batch_size:
                        flush_pending()
                if processed % 250 == 0:
                    logging.info("Обработано кадров: %d", processed)
                yield frame_id, detections
            flush_pending()

        if truth is not None:
            stats = evaluate_dataset(results(), truth, args.iou)
            if stats["frames"] == 0:
                raise ValueError("Не обработано ни одного кадра")
            tpr, fdr = calculate_metrics(stats)
            logging.info(
                "Валидация завершена: кадров=%d, TP=%d, FP=%d, FN=%d, TPR=%.4f, FDR=%.4f",
                stats["frames"], stats["tp"], stats["fp"], stats["fn"], tpr, fdr,
            )
            print(f"Кадров: {stats['frames']}")
            print(f"TP: {stats['tp']}")
            print(f"FP: {stats['fp']}")
            print(f"FN: {stats['fn']}")
            print(f"TPR: {tpr:.4f} ({tpr * 100:.2f}%)")
            print(f"FDR: {fdr:.4f} ({fdr * 100:.2f}%)")
        else:
            for _ in results():
                pass
            if processed == 0:
                raise ValueError("Не обработано ни одного кадра")
            logging.info("Обработано кадров: %d", processed)

        if writer is not None:
            logging.info("Результаты сохранены: %s", args.output)
    except KeyboardInterrupt:
        flush_pending()
        raise
    finally:
        reader.release()
        if writer is not None:
            writer.release()


# Загружает модель и запускает выбранный режим работы.
def run(args: argparse.Namespace) -> None:
    class_names = read_classnames(args.classes)
    model = MODELS[args.model](
        args.weights,
        class_names,
        confidence=args.confidence,
        nms=args.nms,
    )
    logging.info("Загружена модель %s (%s): %s", args.model, type(model).__name__, args.weights)

    if args.mode == "image":
        frame, detections = image_inference_pipeline(args.input, model)
        _print_detections(str(args.input), detections)
        if args.output is not None:
            output_path = _resolve_image_output(args.output, args.input)
            if output_path.resolve() == args.input.resolve():
                raise ValueError("Путь сохранения совпадает с исходным изображением")
            save_image(output_path, draw_rectangles(frame, detections))
            logging.info("Результат сохранен: %s", output_path)
        return

    _process_video_or_validation(args, model)


# Точка входа: разбор аргументов, логирование и обработка ошибок.
def main() -> int:
    args = cli_argument_parser()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("Ошибка: %s", error)
        return 1
    except KeyboardInterrupt:
        logging.warning("Выполнение прервано пользователем")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
