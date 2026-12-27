import argparse
import json
import logging
from contextlib import ExitStack
from pathlib import Path

import cv2

from data import FrameReader, FrameWriter, IMAGE_TYPES, read_classnames, read_image
from metrics import evaluate_dataset, load_ground_truth
from models import DETECTORS, model_weights
from visualization import draw_rectangles


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "car_detection_dataset"
VIDEO_TYPES = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}


def cli_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("image", "video", "validate", "test"),
        help="image — изображение, video — видео или папка, validate — оценка, test — автоматический выбор",
    )
    parser.add_argument("--input", type=Path, help="Изображение, видеофайл или папка кадров")
    parser.add_argument("--model", choices=DETECTORS, default="yolov8n")
    parser.add_argument("--weights", type=Path, help="Свой файл весов выбранной сети (.onnx)")
    parser.add_argument("--classes", type=Path, default=ROOT / "classes.txt")
    parser.add_argument("--annotations", type=Path, help="Файл разметки для валидации")
    parser.add_argument("--output", type=Path, help="Папка для JPEG или имя видео .avi/.mp4")
    parser.add_argument("--show", action="store_true", help="Показать кадры в окне")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--nms", type=float, default=0.45, help="Порог IoU для подавления дублей")
    parser.add_argument("--iou", type=float, default=0.5, help="Порог IoU для оценки качества")
    parser.add_argument("--batch-size", type=int, default=8, help="Размер порции при чтении")
    parser.add_argument("--step", type=int, default=1, help="Интервал между выбранными кадрами")
    args = parser.parse_args()
    if args.input is None:
        args.input = DATASET / "imgs_MOV03478"
        if args.mode in ("image", "test"):
            args.input = args.input / "000000.jpg"
        elif args.mode == "validate" and args.annotations is None:
            args.annotations = DATASET / "mov03478_bboxes.txt"
    if args.mode == "validate" and args.annotations is None:
        parser.error("Для валидации своего набора укажите --annotations")
    if not args.input.exists():
        parser.error(f"Входной путь не найден: {args.input}. Укажите --input или распакуйте учебный датасет.")
    single_image = args.input.is_file() and args.input.suffix.lower() in IMAGE_TYPES
    sequence = args.input.is_dir() or (
        args.input.is_file() and args.input.suffix.lower() in VIDEO_TYPES
    )
    if args.mode == "test":
        args.mode = "image" if single_image else "video"
    if args.mode == "image" and not single_image:
        parser.error("Режим image принимает файл изображения")
    if args.mode in ("video", "validate") and not sequence:
        parser.error("Режимы video и validate принимают видеофайл или папку с кадрами")
    if args.batch_size < 1 or args.step < 1:
        parser.error("--batch-size и --step должны быть положительными")
    if not (0 <= args.conf < 1 and 0 < args.nms <= 1 and 0 < args.iou <= 1):
        parser.error("Допустимые пороги: conf в [0,1), nms и iou в (0,1]")
    return args


def image_inference_pipeline(path, model): #читает одно изобр и запуск-т модель
    frame = read_image(path)
    frame_id = int(path.stem) if path.stem.isdecimal() else 0
    yield frame_id, frame, model.inference(frame)


def video_inference_pipeline(reader, model, batch_size, step): #получает порции кадров и обрабатывает каждый кадр отдельно
    for batch in reader.batches(batch_size, step):
        for frame_id, frame in batch:
            yield frame_id, frame, model.inference(frame)


def process_frames(frames, writer, show, single_image, validation): #получает кадр и обнаружения
    for count, (frame_id, frame, detections) in enumerate(frames, start=1):
        if writer or show:
            marked = draw_rectangles(frame, detections)
            if writer:
                writer.write(frame_id, marked)
            if show:
                cv2.imshow("CAR", marked)
                cv2.waitKey(0 if single_image else 1)
        if not validation:
            boxes = [dict(label="CAR", score=round(d.score, 4), xyxy=[round(v, 1) for v in d.box])
                     for d in detections]
            print(json.dumps(dict(frame=frame_id, detections=boxes)))
        if count % 250 == 0:
            logging.info("Обработано кадров: %d", count)
        yield frame_id, detections


def main():
    args = cli_argument_parser()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(4)
    validation = args.mode == "validate"
    single = args.mode == "image"
    try:
        if args.output and args.output.resolve() in (args.input.resolve(), args.input.resolve().parent):
            raise ValueError("Выберите отдельный путь для записи результатов")
        truth = load_ground_truth(args.annotations) if validation else None
        classes = read_classnames(args.classes)
        weights = args.weights or model_weights(ROOT, args.model)
        model = DETECTORS[args.model](weights, classes, args.conf, args.nms)
        logging.info("Модель %s, вход %s", args.model, args.input)
        with ExitStack() as stack:
            fps = 25
            if single:
                frames = image_inference_pipeline(args.input, model)
            else:
                reader = FrameReader.create(args.input, validation)
                stack.callback(reader.release)
                fps = reader.fps / args.step
                frames = video_inference_pipeline(reader, model, args.batch_size, args.step)
            writer = FrameWriter.create(args.output, fps) if args.output else None
            if writer:
                stack.callback(writer.release)
            if args.show:
                stack.callback(cv2.destroyAllWindows)
            results = process_frames(frames, writer, args.show, single, validation)
            if validation:
                print(json.dumps(evaluate_dataset(results, truth, args.iou), indent=2))
            else:
                for _ in results:
                    pass
        return 0
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
