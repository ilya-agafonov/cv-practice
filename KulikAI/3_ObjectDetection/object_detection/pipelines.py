from __future__ import annotations

import csv
import logging
from argparse import Namespace
from pathlib import Path

from .frames import FrameReader, FrameWriter, save_image
from .metrics import Stats, calculate_frame_stats, calculate_metrics, evaluate_dataset, load_ground_truth
from .models import ModelWrapper
from .utils import Box, Detection, read_classnames, read_image
from .visualization import draw_rectangles


logger = logging.getLogger(__name__)


def _create_detector(args: Namespace) -> ModelWrapper:
    names = read_classnames(args.classes)
    return ModelWrapper.create(args.model, args.weights, names, args.target, args.confidence, args.nms)


def _print_detections(frame_id: int, detections: list[Detection]) -> None:
    for detection in detections:
        print(frame_id, detection.label, f"{detection.confidence:.5f}", *map(round, detection.box))


def image_inference_pipeline(args: Namespace) -> None:
    frame = read_image(args.input)
    detector = _create_detector(args)
    detections = detector.detect(frame)
    _print_detections(0, detections)
    logger.info("Found %d %s objects", len(detections), args.target)
    if args.output:
        path = args.output
        if path.is_dir() or not path.suffix:
            path = path / args.input.name
        if path.resolve() == args.input.resolve():
            raise ValueError("Choose a different output path to preserve the input image")
        save_image(path, draw_rectangles(frame, detections))
        logger.info("Saved image to %s", path)


def _run_sequence(args: Namespace, truth: dict[int, list[Box]] | None) -> dict[int, Stats]:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.output and args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must differ")
    detector = _create_detector(args)
    reader = FrameReader.create(args.input)
    writer = None
    stats = {}
    count = 0
    try:
        if args.output:
            writer = FrameWriter.create(args.output, reader.fps)
        for batch in reader.batches(args.batch_size):
            for frame in batch:
                detections = detector.detect(frame.pixels)
                if truth is None:
                    _print_detections(frame.frame_id, detections)
                else:
                    stats[frame.frame_id] = calculate_frame_stats(
                        detections, truth.get(frame.frame_id, []), args.iou,
                    )
                if writer:
                    frame.pixels = draw_rectangles(frame.pixels, detections)
                count += 1
                if count % 500 == 0:
                    logger.info("%s: processed %d frames", args.model, count)
            if writer:
                writer.write_batch(batch)
    finally:
        reader.release()
        if writer:
            writer.release()
    logger.info("%s: processed %d frames in total", args.model, count)
    return stats


def video_inference_pipeline(args: Namespace) -> None:
    _run_sequence(args, None)


def _save_results(path: Path, stats: dict[int, Stats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame_id", "ground_truth", "predictions", "tp", "fp", "fn"])
        for frame_id, row in stats.items():
            writer.writerow([frame_id, row.tp + row.fn, row.tp + row.fp, row.tp, row.fp, row.fn])


def validation_pipeline(args: Namespace) -> None:
    truth = load_ground_truth(args.annotations, args.target)
    if args.save_results:
        if args.save_results.suffix.lower() != ".csv":
            raise ValueError("--save-results must point to a CSV file")
        for path in (args.input, args.annotations, args.weights, args.classes, args.output):
            if path and path.resolve() == args.save_results.resolve():
                raise ValueError("Choose a separate file for --save-results")
    stats = _run_sequence(args, truth)
    missing = truth.keys() - stats.keys()
    if missing:
        raise ValueError(f"{len(missing)} annotated frames missing from input, first ID: {min(missing)}")
    totals = evaluate_dataset(stats.values())
    tpr, fdr = calculate_metrics(totals)
    print(f"{args.model} {args.target}: TP={totals.tp} FP={totals.fp} FN={totals.fn}")
    print(f"TPR={tpr:.6f} ({tpr:.2%}) FDR={fdr:.6f} ({fdr:.2%})")
    if args.save_results:
        _save_results(args.save_results, stats)
        logger.info("Per-frame statistics saved to %s", args.save_results)
