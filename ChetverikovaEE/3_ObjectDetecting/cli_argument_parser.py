"""
Разбор и валидация аргументов командной строки.

Поддерживаются три режима запуска:
  image       - тестовый режим: обработка одного изображения;
  video       - тестовый режим: обработка видеофайла или директории с кадрами;
  validation  - валидационный режим: запуск на размеченном наборе данных
                с вычислением метрик качества TPR и FDR.
"""
import argparse
import os

MODE_IMAGE = "image"
MODE_VIDEO = "video"
MODE_VALIDATION = "validation"

# Стандартные пути к файлам моделей и классов (относительно корня проекта)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

MODEL_CHOICES = ("ssd_mobilenet", "yolov4_tiny", "retinanet")

DEFAULT_MODEL_PATHS = {
    "ssd_mobilenet": os.path.join(MODELS_DIR, "ssd_mobilenet_v1_pre_nms.onnx"),
    "yolov4_tiny": os.path.join(MODELS_DIR, "yolov4-tiny.onnx"),
    "retinanet": os.path.join(MODELS_DIR, "retinanet-9.onnx"),
}

DEFAULT_CLASSNAMES_PATHS = {
    "ssd_mobilenet": os.path.join(MODELS_DIR, "coco90.txt"),
    "yolov4_tiny": os.path.join(MODELS_DIR, "coco80.txt"),
    "retinanet": os.path.join(MODELS_DIR, "coco80.txt"),
}

DEFAULT_ANCHORS_PATHS = {
    "ssd_mobilenet": os.path.join(MODELS_DIR, "ssd_mobilenet_anchors.npy"),
}

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def build_arg_parser():
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Детектирование объектов (класс CAR) на изображениях и "
                    "видеопотоке средствами DNN-модуля OpenCV. Практическая работа №3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--mode", required=True, choices=(MODE_IMAGE, MODE_VIDEO, MODE_VALIDATION),
                        help="режим запуска: image - одно изображение (тестовый), "
                             "video - видео или директория с кадрами (тестовый), "
                             "validation - набор данных с разметкой (валидационный)")
    parser.add_argument("--model", default="ssd_mobilenet", choices=MODEL_CHOICES,
                        help="используемая модель детектирования")
    parser.add_argument("--model-path", default=None,
                        help="путь к файлу весов модели (ONNX); по умолчанию - "
                             "стандартный путь в каталоге models")
    parser.add_argument("--classnames", default=None,
                        help="путь к файлу с именами классов модели")
    parser.add_argument("--anchors", default=None,
                        help="путь к файлу якорей .npy (только для ssd_mobilenet)")

    src = parser.add_argument_group("источники данных")
    src.add_argument("--image", default=None,
                     help="путь к изображению (режим image)")
    src.add_argument("--video", default=None,
                     help="путь к видеофайлу (режимы video и validation)")
    src.add_argument("--dir", dest="dir", default=None,
                     help="путь к директории с кадрами (режимы video и validation)")
    src.add_argument("--ground-truth", default=None,
                     help="путь к файлу разметки mov03478_bboxes.txt (режим validation)")

    out = parser.add_argument_group("результаты")
    out.add_argument("--save-dir", default=None,
                     help="директория для сохранения изображений/кадров с "
                          "отрисованными прямоугольниками (опционально)")
    out.add_argument("--save-video", default=None,
                     help="путь к видеофайлу для сохранения результата (.mp4/.avi); "
                          "используется вместо --save-dir, если задан")
    out.add_argument("--metrics-file", default=None,
                     help="путь к json-файлу для сохранения метрик TPR/FDR "
                          "(режим validation, опционально)")
    out.add_argument("--show", action="store_true",
                     help="показывать результаты в окне OpenCV (требует GUI)")

    det = parser.add_argument_group("параметры детектирования")
    det.add_argument("--target-class", default="car",
                     help="фильтр классов детектирования (список через запятую, "
                          "пустая строка - без фильтра)")
    det.add_argument("--conf-threshold", type=float, default=0.5,
                     help="порог достоверности детекции")
    det.add_argument("--nms-threshold", type=float, default=0.4,
                     help="порог IoU для подавления не-максимумов")
    det.add_argument("--iou-threshold", type=float, default=0.5,
                     help="порог IoU при сопоставлении детекций с разметкой "
                          "(режим validation)")
    det.add_argument("--batch-size", type=int, default=8,
                     help="размер пачки кадров, извлекаемых из источника")
    det.add_argument("--max-frames", type=int, default=None,
                     help="максимальное число кадров для обработки (для отладки)")

    log = parser.add_argument_group("ведение журнала")
    log.add_argument("--log-file", default=None,
                     help="путь к файлу журнала (опционально)")
    return parser


def validate_arguments(args, parser=None):
    """Проверка режима запуска и согласованности аргументов.

    При ошибках вызывает parser.error (или возбуждает SystemExit),
    поэтому приложение завершается с понятным сообщением, а не трейсбеком.
    """

    def fail(message):
        if parser is not None:
            parser.error(message)
        raise SystemExit("Ошибка аргументов: " + message)

    # Пути к модели и классам: подставляем стандартные, проверяем существование
    if args.model_path is None:
        args.model_path = DEFAULT_MODEL_PATHS[args.model]
    if args.classnames is None:
        args.classnames = DEFAULT_CLASSNAMES_PATHS[args.model]
    if args.model == "ssd_mobilenet" and args.anchors is None:
        args.anchors = DEFAULT_ANCHORS_PATHS["ssd_mobilenet"]

    def check_file_exists(path, option_name):
        if not os.path.isfile(path):
            fail("файл, заданный аргументом %s, не найден: %s\n"
                 "(скачайте модели командой python download_models.py)" % (option_name, path))

    check_file_exists(args.model_path, "--model-path")
    check_file_exists(args.classnames, "--classnames")
    if args.model == "ssd_mobilenet":
        check_file_exists(args.anchors, "--anchors")

    if args.target_class is None:
        args.target_classes = []
    else:
        args.target_classes = [t.strip().lower() for t in args.target_class.split(",") if t.strip()]

    has_video = args.video is not None
    has_dir = args.dir is not None

    if args.mode == MODE_IMAGE:
        if not args.image:
            fail("режим '%s' требует аргумент --image" % MODE_IMAGE)
        check_file_exists(args.image, "--image")

    elif args.mode == MODE_VIDEO:
        if has_video == has_dir:
            fail("режим '%s' требует ровно один аргумент: --video ИЛИ --dir" % MODE_VIDEO)
        if has_dir and not os.path.isdir(args.dir):
            fail("директория с кадрами не найдена: %s" % args.dir)
        if has_video:
            check_file_exists(args.video, "--video")

    elif args.mode == MODE_VALIDATION:
        if has_video == has_dir:
            fail("режим '%s' требует ровно один аргумент: --video ИЛИ --dir" % MODE_VALIDATION)
        if not args.ground_truth:
            fail("режим '%s' требует аргумент --ground-truth (файл разметки)" % MODE_VALIDATION)
        if has_dir and not os.path.isdir(args.dir):
            fail("директория с кадрами не найдена: %s" % args.dir)
        if has_video:
            check_file_exists(args.video, "--video")
        check_file_exists(args.ground_truth, "--ground-truth")
        if not args.target_classes:
            fail("режим '%s' требует указать --target-class (по заданию - car)" % MODE_VALIDATION)

    else:  # pragma: no cover - choices ограничивают значения
        fail("неизвестный режим запуска: %s" % args.mode)

    if args.batch_size < 1:
        fail("--batch-size должен быть положительным числом")
    if args.save_video and not args.save_video.lower().endswith(VIDEO_EXTENSIONS):
        fail("--save-video должен указывать на видеофайл %s" % (VIDEO_EXTENSIONS,))
    return args


def parse_arguments(argv=None):
    """Разбор аргументов командной строки и проверка режима запуска."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    validate_arguments(args, parser)
    return args
