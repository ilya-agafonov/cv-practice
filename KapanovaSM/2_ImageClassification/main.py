"""CLI для BoW-классификатора изображений: train / test / predict.

Потоковая обработка: изображения читаются с диска по одному, не
накапливаются в памяти. Это устраняет OutOfMemory на полной выборке.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
)

from src.data import ArchitectureDataLoader, read_image
from src.extractors import FeatureExtractor
from src.bow.bow import BagOfWords

logger = logging.getLogger("main")


def setup_logging(level: str, log_file: str = "run.log") -> None:
    """Настраивает root-логгер: консоль + файл.

    Создаёт родительский каталог лог-файла, если его нет, — иначе
    logging.FileHandler падает с FileNotFoundError.
    """
    log_path = Path(log_file)
    if log_path.parent and str(log_path.parent) not in ("", "."):
        log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )


def build_extractor(args):
    """Создает экстрактор признаков с учетом параметров CLI."""
    params = {}
    if args.extractor in ("sift", "orb"):
        params["image_size"] = getattr(
            args, "image_size", 640 if args.extractor == "sift" else 300
        )
        params["nfeatures"] = getattr(args, "nfeatures", 1000)
        if args.extractor == "orb":
            params["fast_threshold"] = getattr(args, "fast_threshold", 10)
    else:
        params["layer"] = args.layer
        params["input_size"] = getattr(args, "input_size", 320)
        params["device"] = args.device
    return FeatureExtractor.create(name=args.extractor, **params)


def run_train(args):
    logger.info(
        "Режим train: data=%s model=%s extractor=%s clusters=%d",
        args.data, args.model, args.extractor, args.clusters,
    )

    loader = ArchitectureDataLoader(
        split="trainval", limit_per_class=args.limit_per_class
    )
    paths, labels = loader.load_paths(args.data)
    logger.info("Найдено изображений: %d, классов: %d", len(paths), len(set(labels)))

    extractor = build_extractor(args)
    logger.info("Экстрактор: %s, параметры: %s", extractor.name, extractor.get_params())

    bow = BagOfWords(
        extractor=extractor,
        vocab_size=args.clusters,
        classifier=args.classifier,
        max_descriptors=args.max_descriptors,
        random_state=args.seed,
    )
    bow.train_from_paths(paths, labels)

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    bow.save_model(args.model)
    print(f"Model saved to {args.model}")
    logger.info("Модель сохранена: %s", args.model)


def run_test(args):
    logger.info("Режим test: model=%s data=%s", args.model, args.data)

    bow = BagOfWords()
    bow.load_model(args.model)
    logger.info(
        "Загружена модель: экстрактор=%s, K=%d, классификатор=%s, классов=%d",
        bow.extractor.name, bow.vocab_size, bow.classifier_name, len(bow.class_names),
    )

    loader = ArchitectureDataLoader(split="test", limit_per_class=args.limit_per_class)
    paths, labels = loader.load_paths(args.data)
    logger.info("Тестовых изображений: %d", len(paths))

    known = set(bow.class_names)
    preds, true_labels, kept_paths = [], [], []
    skipped = 0
    for i, (p, lbl) in enumerate(zip(paths, labels), 1):
        if i % 100 == 0:
            logger.info("test: %d/%d", i, len(paths))
        if lbl not in known:
            skipped += 1
            continue
        img_rgb = read_image(p)
        if img_rgb is None:
            skipped += 1
            continue
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        preds.append(bow.predict(img_bgr))
        true_labels.append(lbl)
        kept_paths.append(p)
        del img_rgb, img_bgr

    if skipped:
        logger.warning("Пропущено тестовых изображений: %d", skipped)

    acc = accuracy_score(true_labels, preds)
    bal_acc = balanced_accuracy_score(true_labels, preds)
    report = classification_report(
        true_labels, preds, output_dict=True, zero_division=0
    )
    macro_f1 = report.get("macro avg", {}).get("f1-score", float("nan"))

    print(f"\nTest Accuracy:      {acc * 100:.2f}%")
    print(f"Balanced Accuracy:  {bal_acc * 100:.2f}%")
    print(f"Macro F1:           {macro_f1 * 100:.2f}%\n")
    print("Classification report:")
    print(classification_report(true_labels, preds, zero_division=0))
    logger.info(
        "Итог test: accuracy=%.4f, balanced_accuracy=%.4f, macro_f1=%.4f, n=%d",
        acc, bal_acc, macro_f1, len(preds),
    )

    if args.output:
        out_dir = Path(args.output).parent
        if out_dir and str(out_dir) != ".":
            out_dir.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("path,true,predicted\n")
            for p, t, pr in zip(kept_paths, true_labels, preds):
                f.write(f"{p},{t},{pr}\n")
        print(f"Results saved to {args.output}")

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "report": report,
    }


def run_predict(args):
    logger.info("Режим predict: model=%s image=%s", args.model, args.image)

    bow = BagOfWords()
    bow.load_model(args.model)

    img_rgb = read_image(args.image)
    if img_rgb is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {args.image}")
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    pred = bow.predict(img_bgr)
    print(f"Predicted class: {pred}")
    logger.info("Предсказанный класс: %s", pred)

    hist = bow._image_to_histogram(img_bgr)
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        from src.visualize import plot_histogram, visualize_image_with_histogram
        base = Path(args.image).stem
        plot_histogram(
            hist, save_path=str(save_dir / f"{base}_hist.png"),
            title=f"BoW histogram: {pred}",
        )
        visualize_image_with_histogram(
            img_rgb, hist, save_path=str(save_dir / f"{base}_with_hist.png"),
            title=f"predicted: {pred}",
        )
        print(f"Visualization saved to {save_dir}")


def cli_parser():
    parser = argparse.ArgumentParser(description="BoW Image Classifier")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", help="Path to dataset folder")
    common.add_argument("--model", help="Path to model file (.pkl/.joblib)")
    common.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    common.add_argument("--log-file", default="run.log", help="Path to log file")

    # train
    p_train = subparsers.add_parser("train", parents=[common], help="Train a new model")
    p_train.add_argument(
        "--extractor", required=True, choices=FeatureExtractor.available(),
        help="Feature extraction method",
    )
    p_train.add_argument(
        "--layer", default=None,
        help="Layer name for CNN extractors (e.g., layer4, features.8)",
    )
    p_train.add_argument("--clusters", type=int, default=1000, help="Vocabulary size (K)")
    p_train.add_argument(
        "--classifier", default="linear_svm",
        choices=["svm", "linear_svm", "logreg", "rf", "knn"],
    )
    p_train.add_argument(
        "--max-descriptors", type=int, default=200_000,
        help="Max descriptors for vocabulary",
    )
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--image-size", type=int, default=640)
    p_train.add_argument("--nfeatures", type=int, default=1000)
    p_train.add_argument("--fast-threshold", type=int, default=10)
    p_train.add_argument("--input-size", type=int, default=320)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--limit-per-class", type=int, default=None)
    p_train.set_defaults(func=run_train)

    # test
    p_test = subparsers.add_parser("test", parents=[common], help="Evaluate model")
    p_test.add_argument("--output", help="Save results CSV")
    p_test.add_argument("--limit-per-class", type=int, default=None)
    p_test.set_defaults(func=run_test)

    # predict
    p_pred = subparsers.add_parser("predict", help="Predict class for a single image")
    p_pred.add_argument("--model", required=True)
    p_pred.add_argument("--image", required=True)
    p_pred.add_argument("--save-dir", help="Directory to save visualization")
    p_pred.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p_pred.add_argument("--log-file", default="run.log", help="Path to log file")
    p_pred.set_defaults(func=run_predict)

    return parser


def main():
    parser = cli_parser()
    args = parser.parse_args()
    setup_logging(args.log_level, getattr(args, "log_file", "run.log"))
    logger.info("Аргументы запуска: %s", vars(args))
    try:
        args.func(args)
    except Exception:
        logging.exception("Ошибка выполнения режима '%s'", args.mode)
        sys.exit(1)


if __name__ == "__main__":
    main()