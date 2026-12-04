"""Практическая работа №2: классификация изображений через Bag of Words.

Режимы:
    train   - построение словаря, гистограмм и обучение классификатора;
    test    - оценка качества на тестовой выборке;
    predict - классификация одного изображения с визуализацией гистограммы.
"""

import argparse
import logging
import sys

from bow import CLASSIFIERS
from extractors import EXTRACTORS
from pipelines import run_predict, run_test, run_train
from utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


def _configure_console() -> None:
    """Включает UTF-8 для консольного вывода, в том числе для --help."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _add_global_options(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool = False,
) -> None:
    """Добавляет общие опции.

    В подпарсеры они добавляются с ``argparse.SUPPRESS``, чтобы можно было
    писать как ``main.py --log-file ... train``, так и
    ``main.py train --log-file ...`` без затирания значений по умолчанию.
    """
    if suppress_defaults:
        parser.add_argument(
            "--log-level",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "--log-file",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        return

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Уровень логирования",
    )
    parser.add_argument("--log-file", default=None, help="Файл для логов")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")


def cli_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Классификация изображений архитектурных объектов через BoW",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_global_options(parser)

    subparsers = parser.add_subparsers(dest="mode", required=True)

    data_parser = argparse.ArgumentParser(add_help=False)
    data_parser.add_argument(
        "-d",
        "--data",
        required=True,
        help="Путь к корню набора данных (директория с trainval и test)",
    )
    data_parser.add_argument(
        "--dataset",
        choices=["both", "ext", "nnsu"],
        default="both",
        help="Какой источник использовать: оба, ExtDataset или NNSUDataset",
    )
    data_parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Ограничение числа изображений на класс для быстрых тестов",
    )
    data_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничение общего числа изображений для быстрых тестов",
    )

    train = subparsers.add_parser(
        "train",
        parents=[data_parser],
        help="Обучение модели",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_global_options(train, suppress_defaults=True)
    train.add_argument(
        "-e",
        "--extractor",
        required=True,
        choices=sorted(EXTRACTORS),
        help="Метод извлечения признаков",
    )
    train.add_argument("-m", "--model", required=True, help="Путь для сохранения модели")
    train.add_argument(
        "-k", "--vocab-size", type=int, default=500, help="Размер словаря визуальных слов"
    )
    train.add_argument(
        "-c",
        "--classifier",
        choices=CLASSIFIERS,
        default="svm",
        help="Классификатор",
    )
    train.add_argument(
        "--vocab-images",
        type=int,
        default=300,
        help="Сколько изображений использовать для построения словаря",
    )
    train.add_argument(
        "--max-descriptors",
        type=int,
        default=100_000,
        help="Максимум дескрипторов для K-средних",
    )
    train.add_argument(
        "--no-sqrt-hist",
        action="store_true",
        help="Не применять sqrt к BoW-гистограмме",
    )
    train.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="SIFT/ORB: максимальная сторона изображения",
    )
    train.add_argument(
        "--nfeatures",
        type=int,
        default=1000,
        help="SIFT/ORB: максимум ключевых точек",
    )
    train.add_argument(
        "--layer",
        default=None,
        help="CNN: имя слоя (по умолчанию layer4 / features.8)",
    )
    train.add_argument(
        "--input-size",
        type=int,
        default=224,
        help="CNN: размер входного изображения",
    )
    train.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="CNN: устройство вычислений",
    )

    test = subparsers.add_parser(
        "test",
        parents=[data_parser],
        help="Тестирование модели",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_global_options(test, suppress_defaults=True)
    test.add_argument("-m", "--model", required=True, help="Путь к сохранённой модели")
    test.add_argument(
        "-o",
        "--output",
        default=None,
        help="CSV-файл с результатами классификации",
    )
    test.add_argument(
        "--confusion-matrix",
        default=None,
        help="Путь для сохранения матрицы ошибок (PNG)",
    )

    predict = subparsers.add_parser(
        "predict",
        help="Классификация одного изображения",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_global_options(predict, suppress_defaults=True)
    predict.add_argument("-m", "--model", required=True, help="Путь к сохранённой модели")
    predict.add_argument("-i", "--image", required=True, help="Путь к изображению")
    predict.add_argument(
        "-s",
        "--save-dir",
        default="outputs",
        help="Директория для визуализации",
    )
    predict.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Сколько классов показывать в top-k",
    )
    predict.add_argument(
        "--hist-top-k",
        type=int,
        default=30,
        help="Сколько слов показывать на гистограмме",
    )
    predict.add_argument(
        "--no-show",
        action="store_true",
        help="Не открывать окно с визуализацией, только сохранить",
    )

    return parser


def main() -> int:
    _configure_console()
    parser = cli_argument_parser()
    args = parser.parse_args()

    setup_logging(args.log_level, args.log_file)
    set_seed(args.seed)

    try:
        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        elif args.mode == "predict":
            run_predict(args)
        else:
            parser.error(f"Неизвестный режим: {args.mode}")
    except Exception:  # noqa: BLE001
        logger.exception("Выполнение завершилось ошибкой")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
