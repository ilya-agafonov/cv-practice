"""Детектирование автомобилей и валидация на MOV03478."""
import argparse
import json
from pathlib import Path

import cv2

from detection.detectors import ModelWrapper
from detection.pipelines import run

DATA = Path(__file__).resolve().parent / "dataset" / "car_detection_dataset"


def cli_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "validate"])
    parser.add_argument("--model", choices=["ssd300", "yolov3", "faster-rcnn"], required=True)
    parser.add_argument("--input", type=Path, default=DATA / "imgs_MOV03478")
    parser.add_argument("--annotations", type=Path, default=DATA / "mov03478_bboxes.txt")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--weights", type=Path, help="Local graph or weights, including compatible ONNX")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--classes", type=Path, help="Class names, one per line in output-ID order")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--output", type=Path, help="Directory for images or .mp4/.avi file")
    args = parser.parse_args()
    if args.stride < 1 or (args.limit is not None and args.limit < 1):
        parser.error("stride and limit must be positive")
    if not (0 < args.confidence <= 1 and 0 < args.iou <= 1):
        parser.error("confidence and iou must be in (0, 1]")
    if args.config and not args.weights:
        parser.error("--config requires --weights")
    return args


def main():
    args = cli_argument_parser()
    car_id = None
    if args.classes:
        names = args.classes.read_text(encoding="utf-8-sig").lower().splitlines()
        car_id = [name.strip() for name in names].index("car")
    detector = ModelWrapper(args.model, args.device, args.weights, args.config, car_id)
    print(json.dumps(run(args, detector), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(str(error))
