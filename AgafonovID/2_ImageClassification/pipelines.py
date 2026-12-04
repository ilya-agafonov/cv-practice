"""Пайплайны режимов train, test и predict."""

import csv
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from bow import BagOfWords
from data import LandmarksDataLoader, read_image
from extractors import CLASSICAL, FeatureExtractor
from utils import Timer, ensure_dir, format_duration
from visualization import plot_confusion_matrix, visualize_image_with_histogram

logger = logging.getLogger(__name__)


def _extractor_params(args) -> dict:
    if args.extractor in CLASSICAL:
        return {
            "image_size": args.image_size,
            "nfeatures": args.nfeatures,
        }
    return {
        "layer": args.layer,
        "input_size": args.input_size,
        "device": args.device,
    }


def collect_descriptors(
    extractor: FeatureExtractor,
    paths: list[Path],
    max_per_image: int,
    seed: int,
    log_every: int = 50,
) -> np.ndarray:
    """Извлекает дескрипторы из изображений с ограничением на изображение."""
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []

    for index, path in enumerate(paths, start=1):
        try:
            image = read_image(path)
            descriptors = extractor.detect_and_compute(image)
        except Exception as error:  # noqa: BLE001
            logger.warning("Не удалось обработать %s: %s", path, error)
            continue

        if descriptors is None or len(descriptors) == 0:
            logger.warning("Не найдено дескрипторов: %s", path)
            continue

        if max_per_image > 0 and len(descriptors) > max_per_image:
            chosen = rng.choice(len(descriptors), max_per_image, replace=False)
            descriptors = descriptors[chosen]
        chunks.append(descriptors.astype(np.float32))

        if index % log_every == 0 or index == len(paths):
            logger.info("Дескрипторы: %d/%d изображений", index, len(paths))

    if not chunks:
        raise RuntimeError("Не удалось извлечь ни одного дескриптора")

    result = np.vstack(chunks)
    logger.info(
        "Собрано %d дескрипторов размерности %d", result.shape[0], result.shape[1]
    )
    return result


def run_train(args) -> None:
    """Обучение: словарь -> гистограммы -> классификатор -> сохранение модели."""
    logger.info("Режим train: экстрактор=%s, классификатор=%s", args.extractor, args.classifier)
    timer = Timer()

    with timer:
        loader = LandmarksDataLoader(
            root=args.data,
            dataset=args.dataset,
            max_per_class=args.max_per_class,
            limit=args.limit,
            seed=args.seed,
        )
        paths, labels, class_names = loader.load("train")

        extractor = FeatureExtractor.create(
            args.extractor, **_extractor_params(args)
        )
        model = BagOfWords(
            extractor=extractor,
            vocab_size=args.vocab_size,
            classifier=args.classifier,
            seed=args.seed,
            sqrt_hist=not args.no_sqrt_hist,
        )

        rng = np.random.default_rng(args.seed)
        vocab_count = min(args.vocab_images, len(paths))
        chosen = rng.choice(len(paths), vocab_count, replace=False)
        vocab_paths = [paths[index] for index in chosen]
        per_image = max(1, args.max_descriptors // max(1, vocab_count))

        logger.info(
            "Этап 1/3: словарь из %d изображений, до %d дескрипторов на изображение",
            vocab_count,
            per_image,
        )
        descriptors = collect_descriptors(
            extractor=extractor,
            paths=vocab_paths,
            max_per_image=per_image,
            seed=args.seed,
        )
        model.build_vocabulary(descriptors)
        del descriptors

        logger.info("Этап 2/3: BoW-гистограммы для %d изображений", len(paths))
        histograms = model.compute_histograms(paths)

        logger.info("Этап 3/3: обучение классификатора")
        model.train(histograms, labels, class_names)
        train_predictions = model.predict_histograms(histograms)
        train_accuracy = float(accuracy_score(labels, train_predictions))
        logger.info("Точность на обучающей выборке: %.4f", train_accuracy)

        metadata = {
            "train_size": len(paths),
            "train_accuracy": train_accuracy,
            "vocab_images": vocab_count,
            "max_per_class": args.max_per_class,
            "limit": args.limit,
            "dataset": args.dataset,
            "duration_sec": round(time.perf_counter() - timer.start, 2),
        }
        model.save_model(args.model, metadata=metadata)

    logger.info("Обучение завершено за %s", format_duration(timer.elapsed))


def run_test(args) -> None:
    """Тестирование: загрузка модели, accuracy, отчёт, матрица ошибок."""
    logger.info("Режим test: модель=%s", args.model)
    timer = Timer()

    with timer:
        model = BagOfWords.load_model(args.model)
        loader = LandmarksDataLoader(
            root=args.data,
            dataset=args.dataset,
            max_per_class=args.max_per_class,
            limit=args.limit,
            seed=args.seed,
        )
        paths, labels, class_names = loader.load(
            "test", class_names=model.class_names
        )
        if class_names != model.class_names:
            raise RuntimeError("Порядок классов не совпадает с моделью")

        logger.info("Построение гистограмм для тестовой выборки")
        histograms = model.compute_histograms(paths)
        predictions = model.predict_histograms(histograms)

        accuracy = float(accuracy_score(labels, predictions))
        logger.info("Точность на тестовой выборке: %.4f", accuracy)
        report = classification_report(
            labels,
            predictions,
            labels=np.arange(len(model.class_names)),
            target_names=model.class_names,
            zero_division=0,
        )
        logger.info("Отчёт по классам:\n%s", report)

        matrix = confusion_matrix(
            labels, predictions, labels=np.arange(len(model.class_names))
        )
        if args.confusion_matrix:
            plot_confusion_matrix(
                matrix,
                model.class_names,
                save_path=args.confusion_matrix,
            )
            logger.info("Матрица ошибок сохранена: %s", args.confusion_matrix)

        if args.output:
            ensure_dir(Path(args.output).parent)
            with open(args.output, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream, delimiter=";")
                writer.writerow(["path", "true", "predicted", "correct"])
                for path, true_index, predicted_index in zip(
                    paths, labels, predictions
                ):
                    writer.writerow(
                        [
                            str(path),
                            model.class_names[int(true_index)],
                            model.class_names[int(predicted_index)],
                            int(true_index == predicted_index),
                        ]
                    )
            logger.info("Результаты классификации сохранены: %s", args.output)

    logger.info("Тестирование завершено за %s", format_duration(timer.elapsed))


def run_predict(args) -> None:
    """Классификация одного изображения с визуализацией гистограммы."""
    logger.info("Режим predict: модель=%s, изображение=%s", args.model, args.image)
    model = BagOfWords.load_model(args.model)

    image = read_image(args.image)
    descriptors = model.extractor.detect_and_compute(image)
    histogram = model.compute_histogram(descriptors)
    predicted_class, top = model.predict_top_k(histogram, k=args.top_k)

    logger.info("Предсказанный класс: %s", predicted_class)
    for class_name, score in top:
        logger.info("  %-45s %.4f", class_name, score)

    save_path = None
    if args.save_dir:
        ensure_dir(args.save_dir)
        save_path = Path(args.save_dir) / f"prediction_{Path(args.image).stem}.png"

    figure = visualize_image_with_histogram(
        image,
        histogram,
        predicted_class=predicted_class,
        save_path=save_path,
        top_k=args.hist_top_k,
    )

    if save_path is not None:
        logger.info("Визуализация сохранена: %s", save_path)

    if args.no_show:
        plt.close(figure)
    else:
        plt.show()
