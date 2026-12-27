import argparse
import logging
import os
import sys
import time

import cv2

from data import FrameReader, FrameWriter, read_classnames, read_image
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from models import MODELS, ModelWrapper
from visualization import draw_rectangles

logger = logging.getLogger('detection')
LOG_EVERY = 20 #как часто (в пачках кадров) писать в лог прогресс обработки
GT_CLASS = 'CAR' #класс объектов в файле разметки
TARGET_CLASS = 'car' #соответствующий ему класс модели


def cli_argument_parser():
    parser = argparse.ArgumentParser(description='Детектирование объектов нейросетями средствами модуля DNN OpenCV')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    modes = parser.add_subparsers(dest='mode', required=True)

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument('-m', '--model', required=True, choices=MODELS, help='тип модели')
    model.add_argument('-w', '--weights', required=True, help='ONNX-файл модели')
    model.add_argument('-c', '--classes', required=True, help='файл с именами классов')
    model.add_argument('--conf', type=float, default=0.4, help='порог достоверности')
    model.add_argument('--nms', type=float, default=0.45, help='порог IoU для подавления не-максимумов')

    frames = argparse.ArgumentParser(add_help=False)
    frames.add_argument('-i', '--input', required=True, help='видеофайл или директория с кадрами')
    frames.add_argument('-o', '--output', help='видеофайл (.mp4, .avi) или директория для кадров с результатом')
    frames.add_argument('-b', '--batch-size', type=int, default=16, help='число кадров в пачке чтения и записи')

    image = modes.add_parser('image', parents=[model], help='детектирование на одном изображении')
    image.add_argument('-i', '--input', required=True, help='путь к изображению')
    image.add_argument('-o', '--output', help='директория для изображения с результатом')
    image.add_argument('--no-show', action='store_true', help='не показывать окно с результатом')

    modes.add_parser('video', parents=[model, frames], help='детектирование на видео или директории с кадрами')

    validate = modes.add_parser('validate', parents=[model, frames], help='вычисление TPR и FDR по разметке')
    validate.add_argument('-g', '--ground-truth', required=True, help='файл разметки')
    validate.add_argument('--iou', type=float, default=0.5, help='порог IoU для сопоставления с разметкой')
    return parser.parse_args()


def create_model(args, classnames):
    return ModelWrapper.create(args.model, args.weights, len(classnames), conf_threshold=args.conf,
                               nms_threshold=args.nms)


def same_path(a, b):
    """Указывают ли два пути на одно и то же место"""
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def format_detection(detection, classnames):
    """Строка "<класс> <достоверность> <x1> <y1> <x2> <y2>"."""
    x1, y1, x2, y2 = detection.box
    return f'{classnames[detection.class_id]} {detection.confidence:.3f} {x1} {y1} {x2} {y2}'


def image_inference_pipeline(model, path):
    """Чтение изображения и инференс. Возвращает изображение и список найденных объектов."""
    image = read_image(path)
    return image, model.detect(image)


def video_inference_pipeline(model, reader, classnames, writer=None):
    """Последовательный инференс на каждом кадре. Кадры читаются пачками, если задан writer,
    кадры с отрисованными прямоугольниками записываются тоже пачками. Возвращает список детекций по кадрам."""
    frames_detections = []
    start = time.time()
    for i, batch in enumerate(reader):
        drawn = []
        for name, frame in batch:
            detections = model.detect(frame)
            frames_detections.append(detections)
            if writer:
                drawn.append((name, draw_rectangles(frame, detections, classnames)))
        if writer:
            writer.write_batch(drawn)
        if (i + 1) % LOG_EVERY == 0:
            logger.info('  обработано %d кадров (%.0f с)', len(frames_detections), time.time() - start)
    elapsed = time.time() - start
    logger.info('Обработано %d кадров за %.0f с (%.1f кадров/с)', len(frames_detections), elapsed,
                len(frames_detections) / elapsed if elapsed else 0)
    return frames_detections


def process_frames(args, model, classnames):
    """Запуск video_inference_pipeline с созданием и освобождением читателя и писателя кадров."""
    if args.output and same_path(args.output, args.input):
        raise ValueError('Результат нельзя записывать на место входных данных: исходные кадры будут затерты')
    reader = FrameReader.create(args.input, args.batch_size)
    writer = None
    try:
        writer = FrameWriter.create(args.output, reader.fps) if args.output else None
        frames_detections = video_inference_pipeline(model, reader, classnames, writer)
    finally:
        reader.release()
        if writer:
            writer.release()
    if not frames_detections:
        raise ValueError(f'Не удалось прочитать ни одного кадра: {args.input}')
    if writer:
        logger.info('Результат сохранен: %s', args.output)
    return frames_detections


def run_image(args):
    """Объекты на одном изображении: вывод в консоль, отрисовка, сохранение и показ."""
    if args.output and same_path(args.output, os.path.dirname(args.input)):
        raise ValueError('Директория результата совпадает с директорией изображения: исходный файл будет затерт')
    classnames = read_classnames(args.classes)
    model = create_model(args, classnames)
    image, detections = image_inference_pipeline(model, args.input)
    print(f'Найдено объектов: {len(detections)} (класс, достоверность, x1, y1, x2, y2)')
    for detection in detections:
        print(format_detection(detection, classnames))

    result = draw_rectangles(image, detections, classnames)
    if args.output:
        name = os.path.splitext(os.path.basename(args.input))[0]
        FrameWriter.create(args.output).write_all([(name, result)])
        logger.info('Результат сохранен: %s', args.output)
    if not args.no_show:
        cv2.imshow(model.name, result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(args):
    """Объекты на каждом кадре видео или директории: строки "<id кадра> <класс> <достоверность> <x1> <y1> <x2> <y2>"."""
    classnames = read_classnames(args.classes)
    model = create_model(args, classnames)
    frames_detections = process_frames(args, model, classnames)
    for frame_id, detections in enumerate(frames_detections):
        for detection in detections:
            print(frame_id, format_detection(detection, classnames))


def run_validate(args):
    """Сравнение детекций класса car с разметкой CAR, вывод TP, FP, FN и метрик TPR, FDR."""
    if not 0 < args.iou <= 1:
        raise ValueError('Порог IoU должен быть в интервале (0, 1]')
    classnames = read_classnames(args.classes)
    if TARGET_CLASS not in classnames:
        raise ValueError(f'В файле классов {args.classes} нет класса {TARGET_CLASS}')
    ground_truth = load_ground_truth(args.ground_truth, GT_CLASS)
    logger.info('Разметка: %d объектов %s на %d кадрах', sum(map(len, ground_truth.values())), GT_CLASS,
                len(ground_truth))

    model = create_model(args, classnames)
    frames_detections = process_frames(args, model, classnames)
    tp, fp, fn = evaluate_dataset(frames_detections, ground_truth, classnames.index(TARGET_CLASS), args.iou)
    tpr, fdr = calculate_metrics(tp, fp, fn)
    print(f'\nМодель: {model.name}, порог достоверности {args.conf}, порог IoU {args.iou}')
    print(f'TP = {tp}, FP = {fp}, FN = {fn}')
    print(f'TPR = {tpr:.4f}')
    print(f'FDR = {fdr:.4f}')


def main():
    args = cli_argument_parser()
    logging.basicConfig(level=args.log_level, format='%(asctime)s [%(levelname)s] %(message)s',
                        datefmt='%H:%M:%S')
    modes = {'image': run_image, 'video': run_video, 'validate': run_validate}
    try:
        logger.info('Режим: %s', args.mode)
        modes[args.mode](args)
    except (OSError, ValueError, cv2.error) as e:
        logger.error('%s', e)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning('Прервано пользователем')
        sys.exit(130)
    except Exception:
        logger.exception('Непредвиденная ошибка')
        sys.exit(1)


if __name__ == '__main__':
    main()
