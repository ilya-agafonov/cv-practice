"""CLI и режимы работы: train / test / predict."""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from bag_of_words import BagOfWords, extract_all
from data_loader import LandmarksDataLoader
from feature_extractors import FeatureExtractor
from utils import read_image
from visualization import plot_histogram, visualize_image_with_histogram

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BoW-классификация достопримечательностей"
    )
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", default=None)

    sub = parser.add_subparsers(dest="mode", required=True)

    # train 
    p_train = sub.add_parser("train", help="Обучение модели")
    p_train.add_argument("--data-root", required=True)
    p_train.add_argument("--extractor", required=True,
                         choices=FeatureExtractor.available())
    p_train.add_argument("--layer", default=None)
    p_train.add_argument("--input-size", type=int, default=None)
    p_train.add_argument("--vocab-size", type=int, default=300)
    p_train.add_argument("--max-descriptors", type=int, default=150000)
    p_train.add_argument("--classifier", default="rf", choices=["svm", "rf"])
    p_train.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_train.add_argument("--model-path", required=True)

    # test 
    p_test = sub.add_parser("test", help="Тестирование модели")
    p_test.add_argument("--data-root", required=True)
    p_test.add_argument("--model-path", required=True)
    p_test.add_argument("--output-dir", default="results")
    p_test.add_argument("--device", default=None)

    # predict 
    p_pred = sub.add_parser("predict", help="Классификация одного изображения")
    p_pred.add_argument("--model-path", required=True)
    p_pred.add_argument("--image", required=True)
    p_pred.add_argument("--output-dir", default="results")
    p_pred.add_argument("--top-k", type=int, default=5)
    p_pred.add_argument("--device", default=None)
    p_pred.add_argument("--show", action="store_true")

    return parser


def setup_logging(level: str, log_file: str | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


#  helpers

def _make_extractor_from_args(args) -> FeatureExtractor:
    params: dict = {}
    if args.layer is not None:
        params["layer"] = args.layer
    if args.input_size is not None:
        params["input_size"] = args.input_size
    if args.extractor in ("alexnet", "resnet101"):
        params["device"] = args.device
    return FeatureExtractor.create(args.extractor, **params)


def _make_extractor_from_model(model: BagOfWords, device: str | None) -> FeatureExtractor:
    params = dict(model.extractor_params)
    name = params.pop("name", None)
    if name is None:
        raise ValueError("В модели не сохранено имя экстрактора")
    if device is not None and name in ("alexnet", "resnet101"):
        params["device"] = device
    return FeatureExtractor.create(name, **params)


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    return np.argsort(scores)[::-1][:k]


# режимы

def run_train(args) -> None:
    logger.info("TRAIN: data=%s extractor=%s layer=%s vocab=%d classifier=%s",
                args.data_root, args.extractor, args.layer,
                args.vocab_size, args.classifier)

    loader = LandmarksDataLoader(args.data_root)
    class_names = loader.class_names()
    train_samples = loader.get_samples("train")
    logger.info("Классов: %d, train=%d", len(class_names), len(train_samples))

    extractor = _make_extractor_from_args(args)
    logger.info("Экстрактор: %s, d=%d", type(extractor).__name__, extractor.descriptor_size)

    descriptors_list = extract_all(extractor, train_samples)
    labels = np.array([s.label for s in train_samples], dtype=np.int64)

    bow = BagOfWords(
        vocab_size=args.vocab_size,
        max_descriptors=args.max_descriptors,
        classifier_type=args.classifier,
    )
    bow.class_names = class_names
    bow.extractor_params = {"name": args.extractor, **extractor.get_params()}
    bow.build_vocabulary(descriptors_list)

    histograms = bow.compute_histograms(descriptors_list)
    bow.train(histograms, labels)

    train_acc = accuracy_score(labels, bow.classifier.predict(histograms))
    logger.info("Train accuracy: %.4f", train_acc)

    bow.save_model(args.model_path)
    logger.info("Готово. Модель: %s", args.model_path)


def run_test(args) -> None:
    logger.info("TEST: model=%s data=%s", args.model_path, args.data_root)
    model = BagOfWords.load_model(args.model_path)
    extractor = _make_extractor_from_model(model, args.device)

    loader = LandmarksDataLoader(args.data_root)
    if loader.class_names() != model.class_names:
        raise ValueError("Имена классов в модели и датасете не совпадают")

    test_samples = loader.get_samples("test")
    logger.info("test=%d", len(test_samples))

    descriptors_list = extract_all(extractor, test_samples)
    histograms = model.compute_histograms(descriptors_list)
    labels = np.array([s.label for s in test_samples], dtype=np.int64)

    preds = np.array([model.predict(h) for h in histograms], dtype=np.int64)
    top1 = accuracy_score(labels, preds)
    logger.info("Top-1 accuracy : %.4f", top1)


def run_predict(args) -> None:
    logger.info("PREDICT: model=%s image=%s", args.model_path, args.image)
    model = BagOfWords.load_model(args.model_path)
    extractor = _make_extractor_from_model(model, args.device)

    image = read_image(args.image)
    desc = extractor.detect_and_compute(image)
    hist = model.compute_histogram(desc)
    scores = model.predict_scores(hist)

    top_idx = _top_k_indices(scores, args.top_k)
    pred_idx = int(top_idx[0])
    pred_class = model.class_names[pred_idx] if model.class_names else str(pred_idx)

    logger.info("Предсказанный класс: %s (score=%.4f)", pred_class, scores[pred_idx])
    for rank, idx in enumerate(top_idx, 1):
        name = model.class_names[idx] if model.class_names else str(idx)
        logger.info("  top-%d: %s (%.4f)", rank, name, scores[idx])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    model_stem = Path(args.model_path).stem

    hist_path = out_dir / f"{stem}_{model_stem}_hist.png"
    combo_path = out_dir / f"{stem}_{model_stem}_result.png"

    plot_histogram(hist, save_path=hist_path, show=args.show)
    visualize_image_with_histogram(
        image, hist, pred_class, save_path=combo_path, show=args.show
    )
    logger.info("Графики сохранены: %s, %s", hist_path, combo_path)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)
    try:
        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        elif args.mode == "predict":
            run_predict(args)
    except Exception as e:
        logger.exception("Ошибка выполнения: %s", e)
        raise


if __name__ == "__main__":
    main()