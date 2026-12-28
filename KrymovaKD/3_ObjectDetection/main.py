from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

import cv2

from src.detectors import DETECTOR_REGISTRY, Detection, create_detector
from src.io_utils import FrameReader, FrameWriter, read_classnames
from src.metrics import evaluate_dataset, load_ground_truth
from src.pipelines import image_inference_pipeline, video_inference_pipeline
from src.visualizer import draw_rectangles

logger = logging.getLogger("object_detection")


def cli_argument_parser() -> argparse.ArgumentParser:
    """Настройка парсера аргументов командной строки для трёх режимов работы."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Детектирование автомобилей (класс CAR) с помощью OpenCV DNN (ONNX).",
    )
    parser.add_argument(
        "mode",
        choices=("image", "video", "validate"),
        help="Режим работы: image (одно фото), video (видео или папка кадров), validate (оценка TPR/FDR).",
    )
    parser.add_argument("--input", type=Path, required=True, help="Путь к изображению, видео или папке с кадрами.")
    parser.add_argument(
        "--model",
        choices=tuple(DETECTOR_REGISTRY.keys()),
        default="yolov8",
        help="Семейство модели (по умолчанию: yolov8).",
    )
    parser.add_argument("--weights", type=Path, required=True, help="Путь к файлу весов модели (.onnx).")
    parser.add_argument("--classes", type=Path, default=Path("classes.txt"), help="Путь к файлу классов COCO.")
    parser.add_argument("--annotations", type=Path, default=None, help="Путь к файлу разметки (для режима validate).")
    parser.add_argument("--output", type=Path, default=None, help="Путь для сохранения (папка или видео .mp4/.avi).")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности детекции (по умолчанию 0.25).")
    parser.add_argument("--nms", type=float, default=0.45, help="Порог IoU для NMS (по умолчанию 0.45).")
    parser.add_argument("--iou", type=float, default=0.50, help="Порог IoU для валидации (по умолчанию 0.50).")
    parser.add_argument("--batch-size", type=int, default=8, help="Размер пачки при чтении кадров (по умолчанию 8).")
    parser.add_argument("--show", action="store_true", help="Отображать результат в окне OpenCV.")
    return parser


def main(argv: List[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = cli_argument_parser()
    args = parser.parse_args(argv)

    if args.mode == "validate" and args.annotations is None:
        parser.error("Для режима validate необходимо указать --annotations")

    reader = None
    writer = None

    try:
        class_names = read_classnames(args.classes)
        detector = create_detector(
            model_type=args.model,
            weights_path=args.weights,
            class_names=class_names,
            conf_threshold=args.conf,
            nms_threshold=args.nms,
        )
        logger.info("Загружена модель '%s' из %s", args.model, args.weights)

        if args.mode == "image":
            frame, detections = image_inference_pipeline(args.input, detector)
            logger.info("Обнаружено объектов CAR: %d", len(detections))
            for i, det in enumerate(detections, start=1):
                print(
                    f"  {i}. {det.class_name} | score={det.score:.4f} | "
                    f"bbox=({det.x1:.1f}, {det.y1:.1f}, {det.x2:.1f}, {det.y2:.1f})"
                )

            if args.output or args.show:
                vis = draw_rectangles(frame, detections)
                if args.output:
                    writer = FrameWriter.create(args.output)
                    frame_id = int(args.input.stem) if args.input.stem.isdigit() else 0
                    writer.write_frame(frame_id, vis)
                    logger.info("Результат сохранён в %s", args.output)
                if args.show:
                    cv2.imshow("Detection Result", vis)
                    cv2.waitKey(0)

        elif args.mode == "video":
            reader = FrameReader.create(args.input, batch_size=args.batch_size)
            if args.output:
                writer = FrameWriter.create(args.output, fps=reader.fps)

            for idx, (frame_id, frame, detections) in enumerate(video_inference_pipeline(reader, detector), start=1):
                print(f"Кадр {frame_id}: найдено CAR = {len(detections)}")
                if writer or args.show:
                    vis = draw_rectangles(frame, detections)
                    if writer:
                        writer.write_frame(frame_id, vis)
                    if args.show:
                        cv2.imshow("Detection Stream", vis)
                        if cv2.waitKey(1) & 0xFF == 27:  # Выход по ESC
                            break
                if idx % 200 == 0:
                    logger.info("Обработано кадров: %d", idx)

        elif args.mode == "validate":
            ground_truth = load_ground_truth(args.annotations, target_class="CAR")
            reader = FrameReader.create(args.input, batch_size=args.batch_size)
            if args.output:
                writer = FrameWriter.create(args.output, fps=reader.fps)

            def prediction_stream() -> Iterator[Tuple[int, List[Detection]]]:
                for idx, (frame_id, frame, detections) in enumerate(video_inference_pipeline(reader, detector), start=1):
                    if writer or args.show:
                        vis = draw_rectangles(frame, detections)
                        if writer:
                            writer.write_frame(frame_id, vis)
                        if args.show:
                            cv2.imshow("Validation", vis)
                            if cv2.waitKey(1) & 0xFF == 27:
                                break
                    if idx % 200 == 0:
                        logger.info("Валидация: обработано кадров %d", idx)
                    yield frame_id, detections

            metrics = evaluate_dataset(prediction_stream(), ground_truth, iou_threshold=args.iou)
            print("\n=== Результаты валидации (класс CAR) ===")
            print(f"Обработано кадров : {metrics['frames']}")
            print(f"TP                : {metrics['TP']}")
            print(f"FP                : {metrics['FP']}")
            print(f"FN                : {metrics['FN']}")
            tpr_str = f"{metrics['TPR'] * 100:.2f}%" if metrics["TPR"] is not None else "N/A"
            fdr_str = f"{metrics['FDR'] * 100:.2f}%" if metrics["FDR"] is not None else "N/A"
            print(f"TPR (Recall)      : {tpr_str}")
            print(f"FDR               : {fdr_str}")

        return 0
    except Exception as exc:
        logger.error("Ошибка выполнения: %s", exc)
        return 1
    finally:
        if reader is not None:
            reader.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())