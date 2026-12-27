import argparse
import logging
from pathlib import Path

import cv2

from frames import FrameReader, FrameWriter, IMAGES, VIDEOS
from metrics import evaluate_dataset, load_ground_truth
from models import MODELS
from utils import draw_rectangles, read_classnames, read_image

ROOT = Path(__file__).resolve().parent


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Детектирование автомобилей через OpenCV DNN")
    parser.add_argument("mode", choices=["test", "validate"])
    parser.add_argument("--input", type=Path, required=True, help="Изображение, папка или видео")
    parser.add_argument("--model", choices=MODELS, default="yolo11s")
    parser.add_argument("--weights", type=Path, help="Свой файл ONNX")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("--annotations", type=Path, help="Разметка MOV03478")
    parser.add_argument("--output", type=Path, help="Папка или видеофайл")
    parser.add_argument("--show", action="store_true", help="Открыть окно просмотра")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--nms", type=float, default=0.45, help="Порог подавления дублей")
    parser.add_argument("--iou", type=float, default=0.5, help="Порог совпадения с разметкой")
    parser.add_argument("--batch", type=int, default=4, help="Число кадров за чтение")
    parser.add_argument("--start", type=int, help="Перенумеровать кадры начиная с этого ID")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error("Входной путь не существует")
    if args.batch < 1 or not (0 <= args.conf <= 1 and 0 <= args.nms <= 1 and 0 < args.iou <= 1):
        parser.error("Нужны batch >= 1, conf и nms от 0 до 1, 0 < iou <= 1")
    if args.mode == "validate" and not args.annotations:
        parser.error("Для validate нужен --annotations")
    if args.output and args.output.resolve() == args.input.resolve():
        parser.error("Выберите отдельный путь для результатов")
    return args


# Возвращаем исходное изображение и найденные на нём автомобили.
def image_inference_pipeline(path, model):
    frame = read_image(path)
    return frame, model.detect(frame)


# Читаем кадры, в сеть по одному.
def video_inference_pipeline(reader, model, batch_size):
    for batch in reader.batches(batch_size):
        for number, frame in batch:
            yield number, frame, model.detect(frame)


# При необходимости рисуем рамки и передаём дальше номер кадра и список обнаружений.
def predictions(stream, writer, args, single):
    pending = []
    count = 0
    for number, frame, detections in stream:
        count += 1
        if args.mode == "test":
            print(f"Кадр {number}, машин: {len(detections)}")
            for det in detections:
                print(f"  CAR {det.score:.3f} {det.box}")
        if writer or args.show:
            view = draw_rectangles(frame, detections)
            if writer:
                pending.append((number, view))
                if len(pending) == args.batch:
                    writer.write_batch(pending)
                    pending.clear()
            if args.show:
                cv2.imshow("CAR", view)
                if cv2.waitKey(0 if single else 1) == 27:
                    raise KeyboardInterrupt
        if count % 100 == 0:
            logging.info("Обработано кадров: %d", count)
        yield number, detections
    if writer:
        writer.write_batch(pending)
    if not count:
        raise ValueError("Видео не содержит доступных кадров")
    logging.info("Всего кадров: %d", count)


# Готовим модель и источник кадров, затем запускаем тест или валидацию.
def main():
    # Определяем режим запуска и проверяем, подходит ли источник для валидации.
    args = cli_argument_parser()
    single = args.input.is_file() and args.input.suffix.lower() in IMAGES
    if single and args.mode == "validate":
        raise ValueError("Для валидации укажите папку или видео")

    # Для валидации загружаем эталонные рамки CAR по номерам кадров.
    truth = load_ground_truth(args.annotations) if args.mode == "validate" else None

    # Выбираем файл ONNX и загружаем сеть
    weights = args.weights or ROOT / "models" / (args.model + ".onnx")
    logging.info("Модель %s, веса %s", args.model, weights)
    model = MODELS[args.model](weights, read_classnames(args.classes), args.conf, args.nms)
    reader = writer = None
    try:
        # Одиночное изображение обрабатываем сразу, папку или видео — по запросу.
        if single:
            frame, detections = image_inference_pipeline(args.input, model)
            stream = [(0, frame, detections)]
        else:
            reader = FrameReader.create(args.input, args.start)
            # Создаём генератор. Чтение начнётся при первом запросе кадра.
            stream = video_inference_pipeline(reader, model, args.batch)

        # Если указан --output, готовим запись кадров в папку или видеофайл.
        if args.output:
            output = args.output
            if (args.input.is_file() and not single and
                    (output.is_dir() or output.suffix.lower() not in VIDEOS)):
                output = output / (args.input.stem + "_detected.mp4")
            if output.resolve() == args.input.resolve():
                raise ValueError("Выход совпадает с исходным файлом")
            writer = FrameWriter.create(output, reader.fps if reader else 25)

        # Генератор отвечает за вывод, отрисовку и передачу результатов для оценки.
        results = predictions(stream, writer, args, single)
        if truth is not None:
            # Цикл внутри evaluate_dataset запускает чтение кадров и подсчёт TP, FP и FN.
            evaluate_dataset(results, truth, args.iou)
        else:
            # В режиме test перебираем генератор, чтобы выполнить вывод и сохранение.
            for _ in results:
                pass
    finally:
        # Освобождаем ресурсы даже при ошибке или прерывании через Ctrl + C.
        if reader:
            reader.release()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cv2.setNumThreads(1)
    try:
        main()
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        raise SystemExit(1)
    except KeyboardInterrupt:
        logging.warning("Обработка прервана")
        raise SystemExit(130)
