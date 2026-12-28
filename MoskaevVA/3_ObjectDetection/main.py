"""Детектирование автомобилей на изображениях, в видео и последовательностях кадров."""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
import logging
from pathlib import Path

import cv2

from frames import IMAGES
from metrics import evaluate_dataset, load_ground_truth
from models import MODELS
from pipelines import image_inference_pipeline, video_inference_pipeline

ROOT = Path(__file__).resolve().parent


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "validate"])
    parser.add_argument("--input", type=Path, required=True, help="Изображение, видео или каталог")
    parser.add_argument("--model", choices=MODELS, default="yolov5n")
    parser.add_argument("--weights", type=Path, help="Путь к весам ONNX")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("--gt", type=Path, help="Разметка MOV03478 для валидации")
    parser.add_argument("--output", type=Path, help="Каталог JPEG или файл AVI/MP4")
    parser.add_argument("--show", action="store_true", help="Показывать кадры в окне")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--iou", type=float, default=0.5, help="Порог совпадения с разметкой")
    parser.add_argument("--nms", type=float, default=0.45, help="Порог подавления дубликатов")
    parser.add_argument("--batch", type=int, default=4, help="Размер пачки кадров")
    parser.add_argument("--start", type=int, help="Принудительный номер первого кадра")
    args = parser.parse_args()
    args.weights = args.weights or ROOT / f"{args.model}.onnx"
    if not (args.input.is_file() or args.input.is_dir()):
        parser.error(f"Нет входного файла или каталога {args.input}")
    args.single = args.input.is_file() and args.input.suffix.lower() in IMAGES
    if args.mode == "validate" and (args.single or not args.gt):
        parser.error("Для validate нужны каталог или видео и файл --gt")
    if args.mode == "test" and args.gt:
        parser.error("--gt применяется в режиме validate")
    if args.start is not None and (args.start < 0 or args.single):
        parser.error("--start задаёт неотрицательный ID первого кадра последовательности")
    if args.batch < 1:
        parser.error("Размер пачки должен быть положительным")
    if not (0 <= args.conf < 1 and 0 < args.nms <= 1 and 0 < args.iou <= 1):
        parser.error("Требуются 0 ≤ conf < 1, 0 < nms, iou ≤ 1")
    if args.weights.suffix.lower() != ".onnx":
        parser.error("Укажите файл весов в формате ONNX")
    for path in (args.weights, args.classes, args.gt):
        if path is not None and not path.is_file():
            parser.error(f"Файл не найден: {path}")
    if args.output:
        dest = args.output.resolve()
        video = dest.suffix.lower() in {".avi", ".mp4"}
        if dest.suffix.lower() in IMAGES or (args.single and video):
            parser.error("Для сохранения отдельных изображений укажите каталог")
        if dest.exists() and dest.is_dir() == video:
            parser.error("Тип существующего пути не соответствует формату вывода")
        if dest == args.input.resolve() or (args.single and dest == args.input.resolve().parent):
            parser.error("Выберите отдельный путь для вывода")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = cli_argument_parser()
    try:
        truth = load_ground_truth(args.gt) if args.mode == "validate" else None
        logging.info("Загрузка модели %s", args.model)
        detector = MODELS[args.model](args.weights, args.classes, args.conf, args.nms)
        pipeline = image_inference_pipeline if args.single else video_inference_pipeline
        with closing(pipeline(args, detector)) as results:
            if truth is None:
                for index, detections in results:
                    print(json.dumps({"frame": index, "detections": [asdict(d) for d in detections]}))
            else:
                report = evaluate_dataset(results, truth, args.iou)
                print(json.dumps(dict(model=args.model, conf=args.conf, iou=args.iou,
                                      nms=args.nms, **report), indent=2))
    except (OSError, ValueError, cv2.error, OverflowError) as error:
        logging.error("%s", error)
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
