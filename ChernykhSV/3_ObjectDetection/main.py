import argparse
import os
import sys
import time

from pipelines import image_inference_pipeline, video_inference_pipeline, validation_pipeline
from model_wrapper import ACCESS_MODEL_NAME, create_model
from frame_reader import ImageReader, VideoReader, ImageSequenceReader
from frame_writer import FrameWriter
from evaluation import load_ground_truth

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def cli_parse_argument():
    parser = argparse.ArgumentParser(description="Детектирование объектов (класс CAR) через OpenCV DNN")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["test", "validation"],
        required=True,
        help="Режим работы: test или validation",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(ACCESS_MODEL_NAME.keys()),
        default="yolo26",
        help="Выбор модели детектирования",
    )
    parser.add_argument("--path-to-markers", type=str, help="Путь к файлу разметки mov03478_bboxes.txt")
    parser.add_argument("--input", type=str, required=True, help="Путь к фото, видео или папке с кадрами")
    parser.add_argument("--output", type=str, default=None, help="Папка или видеофайл для сохранения результатов")
    parser.add_argument("--confidence-threshold", type=float, default=0.5, help="Порог уверенности")
    parser.add_argument("--nms-threshold", type=float, default=0.4, help="Порог NMS")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Порог IoU для валидации")
    parser.add_argument("--max-frames", type=int, default=None, help="Лимит кадров (для быстрой проверки)")
    return parser.parse_args()


def create_reader(input_path: str):
    if os.path.isdir(input_path):
        return ImageSequenceReader(input_path)
    if input_path.lower().endswith(VIDEO_EXTENSIONS):
        return VideoReader(input_path)
    if input_path.lower().endswith(IMAGE_EXTENSIONS):
        return ImageReader(input_path)
    raise ValueError(f"Неподдерживаемый источник: {input_path}")


def run_test(model, reader, writer, args) -> int:
    if isinstance(reader, ImageReader):
        frame = reader.read_frame()
        detections = image_inference_pipeline(model, frame, writer=writer)
        print(f"Найдено объектов: {len(detections)}")
        for det in detections:
            print(det)
        processed = 1
    else:
        results = video_inference_pipeline(
            model,
            reader,
            writer=writer,
            max_frames=args.max_frames,
        )
        processed = len(results)

    return processed


def run_validation(model, reader, writer, args) -> tuple[int, dict]:
    if not args.path_to_markers:
        raise ValueError("Для режима validation укажи --path-to-markers")
    ground_truth = load_ground_truth(args.path_to_markers, target_class="CAR")

    return validation_pipeline(
        model,
        reader,
        ground_truth,
        iou_threshold=args.iou_threshold,
        writer=writer,
        max_frames=args.max_frames,
    )


def main():
    args = cli_parse_argument()

    model = create_model(
        model_name=args.model,
        conf_threshold=args.confidence_threshold,
        nms_threshold=args.nms_threshold,
    )
    reader = create_reader(args.input)
    writer = FrameWriter.create(args.output) if args.output else None

    start_time = time.perf_counter()

    if args.mode == "test":
        processed = run_test(model, reader, writer, args)
        elapsed = time.perf_counter() - start_time
        fps = processed / elapsed if elapsed > 0 else 0.0
        print(f"\nОбработано кадров: {processed}, время: {elapsed:.2f} с, FPS: {fps:.2f}")
        return 0

    elif args.mode == "validation":
        processed, metrics = run_validation(model, reader, writer, args)
        elapsed = time.perf_counter() - start_time
        fps = processed / elapsed if elapsed > 0 else 0.0
        print(f"\nОбработано кадров: {processed}, время: {elapsed:.2f} с, FPS: {fps:.2f}")
        print(
            f"Итоговые метрики ({args.model}, conf={args.confidence_threshold}, iou={args.iou_threshold}):\n"
            f"  TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}\n"
            f"  TPR = {metrics['tpr']:.4f} ({metrics['tpr'] * 100:.2f}%)\n"
            f"  FDR = {metrics['fdr']:.4f} ({metrics['fdr'] * 100:.2f}%)"
        )
        return 0

    raise ValueError(f"Неизвестный режим: {args.mode}")


if __name__ == "__main__":
    sys.exit(main())