import argparse
from pathlib import Path

import cv2

from download_models import MODEL_DIR, SOURCES
from frames import FrameReader, FrameWriter, IMAGES
from metrics import load_ground_truth, calculate_frame_stats, calculate_metrics
from models import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "car_detection_dataset"
FRAMES = DATA / "imgs_MOV03478"


def main():
    args = cli_argument_parser()
    model = YOLO(args.weights, args.classes, args.conf)

    validate = args.mode == "validate"
    if validate:
        truth = load_ground_truth(args.annotations)

    reader = FrameReader.create(args.input, validate)
    writer = None
    try:
        if args.output:
            writer = FrameWriter.create(args.output, reader.fps)

        predictions = video_inference_pipeline(model, reader, writer, args)
        if validate:
            tp, fp, fn = evaluate_dataset(predictions, truth)
            print_metrics(tp, fp, fn)
    finally:
        reader.release()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


def video_inference_pipeline(model, reader, writer, args):
    predictions = []
    draw = writer is not None or args.show

    if args.mode == "validate" and args.input.resolve() == FRAMES.resolve():
        if args.limit is None:
            reader.check_sequence(3456)

    for batch in reader.batches(args.limit):
        for frame in batch:
            detections = image_inference_pipeline(model, frame.image, draw)

            if args.mode == "validate":
                size = frame.image.shape[:2]
                predictions.append((frame.number, size, detections))
                if len(predictions) % 250 == 0:
                    print(f"Обработано кадров — {len(predictions)}")
            else:
                print_detections(frame.name, detections)

            if writer:
                writer.write(frame)
            if args.show:
                cv2.imshow("CAR", frame.image)
                if cv2.waitKey(0) == 27:  # Esc
                    print("Просмотр прерван. Учтены только показанные кадры.")
                    return predictions
    return predictions


def image_inference_pipeline(model, image, draw):
    detections = model.detect(image)
    if draw:
        draw_rectangles(image, detections)
    return detections


def print_detections(name, detections):
    print(f"{name} — найдено {len(detections)}")
    for score, box in detections:
        x1, y1, x2, y2 = box
        print(f"  CAR {score:.2f} ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})")


def evaluate_dataset(predictions, truth):
    """Сравниваем найденные машины с разметкой того же кадра."""
    tp = fp = fn = 0
    for number, size, detections in predictions:
        height, width = size
        targets = truth.get(number, [])
        for x1, y1, x2, y2 in targets:
            if x2 > width or y2 > height:
                raise ValueError(f"Разметка выходит за границы кадра {number}")

        found, extra, missed = calculate_frame_stats(detections, targets)
        tp += found
        fp += extra
        fn += missed

    print(f"Всего обработано кадров — {len(predictions)}")
    return tp, fp, fn


def print_metrics(tp, fp, fn):
    if tp + fn == 0:
        print("В проверенных кадрах нет разметки CAR. TPR условно принят равным 0.")
    if tp + fp == 0:
        print("Нет обнаружений CAR. FDR условно принят равным 0.")
    tpr, fdr = calculate_metrics(tp, fp, fn)
    print(f"TP={tp}  FP={fp}  FN={fn}")
    print(f"TPR={tpr:.4f}  FDR={fdr:.4f}")


def draw_rectangles(image, detections):
    color = (90, 237, 135)
    height, width = image.shape[:2]
    for score, box in detections:
        x1, y1, x2, y2 = map(round, box)
        x2 = min(x2, width - 1)
        y2 = min(y2, height - 1)
        top_left = (min(x1, x2), min(y1, y2))
        cv2.rectangle(image, top_left, (x2, y2), color, 2)

        x = max(0, min(x1, width - 80))
        y = min(height - 1, max(y1, 21))
        cv2.rectangle(image, (x, y - 21), (x + 80, y), color, -1)
        cv2.putText(image, f"CAR {score:.2f}", (x + 3, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Поиск автомобилей на снимке, в папке или видео")
    parser.add_argument("mode", choices=["image", "sequence", "validate"])
    parser.add_argument("-m", "--model", choices=list(SOURCES), default="yolov8n")
    parser.add_argument("-i", "--input", type=Path, help="Снимок, папка кадров или видео")
    parser.add_argument("-o", "--output", type=Path, help="Папка результатов или видео .avi/.mp4")
    parser.add_argument("--show", action="store_true", help="Просмотр кадров по нажатию клавиши")
    parser.add_argument("--limit", type=int, help="Обработать первые N кадров")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности (по умолчанию 0.25)")
    parser.add_argument("--weights", type=Path, help="Своя ONNX-модель с тем же входом и выходом")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("-a", "--annotations", type=Path, help="Разметка для validate")
    args = parser.parse_args()
    if args.weights is None:
        args.weights = MODEL_DIR / f"{args.model}.onnx"
    if args.input is None:
        args.input = FRAMES
        if args.mode == "image":
            args.input = FRAMES / "000000.jpg"

    check_arguments(parser, args)
    return args


def check_arguments(parser, args):
    if not 0 <= args.conf <= 1:
        parser.error("Порог должен быть от 0 до 1")
    if args.limit is not None and args.limit < 1:
        parser.error("Количество кадров должно быть положительным")
    if not args.weights.is_file():
        parser.error(f"Нет файла {args.weights}. Запустите python download_models.py")
    if not args.input.exists():
        parser.error(f"Нет файла или папки {args.input}")
    is_image = args.input.is_file() and args.input.suffix.lower() in IMAGES
    if args.mode == "image" and not is_image:
        parser.error("В режиме image укажите файл изображения")
    if args.mode != "image" and is_image:
        parser.error("Для последовательности укажите папку или видео")
    if args.mode == "validate" and not args.annotations:
        if args.input.resolve() != FRAMES.resolve():
            parser.error("Для своего набора укажите файл разметки через --annotations")
        args.annotations = DATA / "mov03478_bboxes.txt"
    if args.annotations and args.mode != "validate":
        parser.error("Разметка используется только в режиме validate")
    if args.output:
        src, dst = args.input.resolve(), args.output.resolve()
        if dst == src or (src.is_file() and dst == src.parent):
            parser.error("Результаты должны быть отделены от исходных данных")
        if not dst.is_dir() and dst.suffix.lower() in IMAGES:
            parser.error("Для сохранения изображений укажите папку, а не имя снимка")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv2.error) as error:
        raise SystemExit(f"Ошибка — {error}")
