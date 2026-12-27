import argparse
import json
import logging
from contextlib import ExitStack
from pathlib import Path

import cv2

from evaluation import calculate_metrics, evaluate_dataset, load_ground_truth
from frames import VIDEO_CODECS, Frame, FrameReader, FrameWriter
from image_io import IMAGE_EXTENSIONS, read_classnames, save_image
from inference import (
    PreviewStopped, draw_rectangles, image_inference_pipeline, show_frame, video_inference_pipeline,
)
from models import MODELS, Detection


ROOT = Path(__file__).resolve().parent


def threshold(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect cars with OpenCV DNN")
    modes = parser.add_subparsers(dest="mode", required=True)
    test = modes.add_parser("test", help="Detect cars on an image, image sequence or video")
    validate = modes.add_parser("validate", help="Evaluate a sequence or video with ground truth")
    validate.add_argument("--annotations", type=Path, required=True, help="Ground truth text file")
    validate.add_argument("--iou", type=threshold, default=0.5, help="IoU for matching (default: 0.5)")

    for mode in (test, validate):
        mode.add_argument("--input", type=Path, required=True, help="Image, image directory or video")
        mode.add_argument("--model", choices=MODELS, default="yolov8")
        mode.add_argument("--weights", type=Path, help="Use a local ONNX file instead of downloading weights")
        mode.add_argument("--classes", type=Path, default=ROOT / "coco.names", help="Class names file")
        mode.add_argument("--output", type=Path, help="Output image, directory, AVI or MP4")
        mode.add_argument("--show", action="store_true", help="Show live detections (Esc or Q to stop)")
        mode.add_argument("--confidence", type=threshold, default=0.25, help="Minimum confidence (default: 0.25)")
        mode.add_argument("--nms-iou", type=threshold, default=0.45, help="NMS IoU threshold (default: 0.45)")
        mode.add_argument("--batch-size", type=int, default=8, help="Frames read at once (default: 8)")
        mode.add_argument("--first-frame-id", type=int, help="Override the ID of the first frame")
        mode.add_argument("--threads", type=int, default=4, help="OpenCV CPU threads (default: 4)")

    args = parser.parse_args()
    mode = test if args.mode == "test" else validate
    if args.batch_size < 1 or args.threads < 1:
        mode.error("--batch-size and --threads must be positive")
    if args.first_frame_id is not None and args.first_frame_id < 0:
        mode.error("--first-frame-id must be non-negative")
    return args


def image_output_path(source: Path, output: Path) -> Path:
    if output.is_dir():
        return output / source.name
    extension = output.suffix.lower()
    if extension in VIDEO_CODECS:
        raise ValueError("A single image requires an image file or a directory as output")
    return output if extension in IMAGE_EXTENSIONS else output / source.name


def print_detections(frame: Frame, detections: list[Detection]) -> None:
    objects = [
        {
            "box": [round(coordinate, 2) for coordinate in detection.box],
            "class": detection.class_name,
            "confidence": round(detection.confidence, 4),
        }
        for detection in detections
    ]
    print(json.dumps({"frame_id": frame.id, "file": frame.name, "detections": objects}))


def run(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")
    single_image = args.input.is_file() and args.input.suffix.lower() in IMAGE_EXTENSIONS
    if single_image and args.mode == "validate":
        raise ValueError("Validation requires an image directory or a video")

    output = args.output
    if single_image and output is not None:
        output = image_output_path(args.input, output)
    if output is not None and (
        output.resolve() == args.input.resolve()
        or (output.exists() and output.samefile(args.input))
    ):
        raise ValueError(f"Output would overwrite the input: {args.input}")

    ground_truth = load_ground_truth(args.annotations) if args.mode == "validate" else None
    classnames = read_classnames(args.classes)
    model_type = MODELS[args.model]
    weights = args.weights or model_type.default_weights(ROOT / "models")
    model = model_type(weights, classnames, args.confidence, args.nms_iou)
    logging.info("Loaded %s weights from %s", args.model, weights)

    if single_image:
        frame, detections = image_inference_pipeline(args.input, model, args.first_frame_id or 0)
        print_detections(frame, detections)
        if args.show or output is not None:
            annotated = draw_rectangles(frame.image, detections)
            if output is not None:
                save_image(output, annotated)
            if args.show:
                show_frame(annotated)
        return

    with ExitStack() as stack:
        reader = stack.enter_context(FrameReader.create(args.input, args.first_frame_id))
        writer = stack.enter_context(FrameWriter.create(output, reader.fps)) if output else None
        predictions = video_inference_pipeline(reader, model, args.batch_size, writer, show=args.show)
        if ground_truth is None:
            for frame, detections in predictions:
                print_detections(frame, detections)
            return

        by_frame = ((frame.id, detections) for frame, detections in predictions)
        stats = evaluate_dataset(by_frame, ground_truth, args.iou)
    tpr, fdr = calculate_metrics(stats)
    print(f"TP: {stats.tp}  FP: {stats.fp}  FN: {stats.fn}")
    print(f"TPR: {tpr:.4f}  FDR: {fdr:.4f}")


def main() -> int:
    args = cli_argument_parser()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        cv2.setNumThreads(args.threads)
        run(args)
    except PreviewStopped:
        logging.info("Playback stopped by user")
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
