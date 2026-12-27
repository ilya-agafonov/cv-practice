from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from object_detection.pipelines import image_inference_pipeline, validation_pipeline, video_inference_pipeline
from object_detection.weights import MODEL_DIR, WEIGHTS


def probability(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a value in (0, 1]")
    return number


def cli_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Road vehicle detection with OpenCV DNN.")
    modes = parser.add_subparsers(dest="mode", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--input", type=Path, required=True, help="Image, video or directory of frames")
    shared.add_argument("--model", choices=WEIGHTS, default="yolov5n", help="Detector architecture")
    shared.add_argument("--weights", type=Path, help="Local ONNX file instead of the standard checkpoint")
    shared.add_argument("--classes", type=Path, default=MODEL_DIR / "coco.names", help="One class per line")
    shared.add_argument("--target", type=str.upper, default="CAR", help="Class to detect (default: CAR)")
    shared.add_argument("--confidence", type=probability, default=0.20, help="Minimum detection score")
    shared.add_argument("--nms", type=probability, default=0.45, help="NMS IoU threshold")
    shared.add_argument("--output", type=Path, help="Annotated image, video or directory of frames")

    image = modes.add_parser("image", parents=[shared], help="Detect objects on one image")
    image.set_defaults(handler=image_inference_pipeline)
    sequence = argparse.ArgumentParser(add_help=False)
    sequence.add_argument("--batch-size", type=int, default=8, help="Frames to read at once")
    video = modes.add_parser("video", parents=[shared, sequence], help="Process a video or image sequence")
    video.set_defaults(handler=video_inference_pipeline)
    validate = modes.add_parser("validate", parents=[shared, sequence], help="Evaluate a labeled sequence")
    validate.add_argument("--annotations", type=Path, required=True, help="Ground truth in MOV03478 format")
    validate.add_argument("--iou", type=probability, default=0.5, help="Minimum IoU for matching")
    validate.add_argument("--save-results", type=Path, help="Per-frame TP, FP and FN in CSV")
    validate.set_defaults(handler=validation_pipeline)
    return parser


def main() -> int:
    args = cli_argument_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        logging.error("Application failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logging.warning("Interrupted by user")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
