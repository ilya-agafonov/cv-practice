import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from bow import BagOfWords
from data import ArchitectureDataLoader, read_image
from features import FeatureExtractor


def run_train(args):
    samples = ArchitectureDataLoader(args.data).load("trainval")
    labels = [label for _, label in samples]
    if len(set(labels)) < 2:
        raise ValueError("Для обучения нужны минимум два класса.")
    extractor = FeatureExtractor.create(args.method, args.layer)
    model = BagOfWords(args.method, args.words, args.classifier, extractor.layer)
    if model.layer:
        logging.info("Извлечение признаков: %s, слой %s", model.method, model.layer)
    rng = np.random.default_rng(111)
    # Для словаря достаточно части снимков и дескрипторов.
    pool = []
    for i in rng.choice(len(samples), min(500, len(samples)), replace=False):
        descriptors = extractor.detect_and_compute(read_image(samples[i][0]))
        if len(descriptors):
            rows = rng.choice(len(descriptors), min(64, len(descriptors)), replace=False)
            pool.append(descriptors[rows])
    if not pool:
        raise ValueError("Не найдено признаков для словаря.")
    logging.info("Построение словаря из %d слов", args.words)
    model.fit_dictionary(np.vstack(pool))
    logging.info("Обучение по %d изображениям", len(samples))
    # Теперь строим по тому же словарю гистограмму для каждого снимка.
    histograms = [model.histogram(extractor.detect_and_compute(read_image(path)))
                  for path, _ in samples]
    model.fit_classifier(histograms, labels)
    model.save_model(args.model)
    logging.info("Модель сохранена в %s", args.model)


def run_test(args):
    model = BagOfWords.load_model(args.model)
    extractor = FeatureExtractor.create(model.method, model.layer)
    samples = ArchitectureDataLoader(args.data).load("test")
    correct = 0
    for path, label in samples:
        if label not in model.classifier.classes_:
            raise ValueError(f"Неизвестный тестовый класс {label}")
        histogram = model.histogram(extractor.detect_and_compute(read_image(path)))
        correct += int(model.predict([histogram])[0] == label)
    print(f"Accuracy = {correct / len(samples):.2%} ({correct}/{len(samples)})")


def plot_histogram(axis, histogram):
    axis.bar(np.arange(len(histogram)), histogram, width=1)
    axis.set(xlabel="Номер визуального слова", ylabel="Доля дескрипторов")


def visualize_image_with_histogram(image, histogram, label, output):
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    left.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    left.set_title(label)
    left.axis("off")
    plot_histogram(right, histogram)
    if output:
        figure.savefig(output)
    else:
        plt.show()
    plt.close(figure)


def run_predict(args):
    model = BagOfWords.load_model(args.model)
    image = read_image(args.image)
    extractor = FeatureExtractor.create(model.method, model.layer)
    histogram = model.histogram(extractor.detect_and_compute(image))
    label = model.predict([histogram])[0]
    print(f"Класс: {label}")
    visualize_image_with_histogram(image, histogram, label, args.output)


def main():
    parser = argparse.ArgumentParser(description="Классификация изображений методом BoW")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="Обучить словарь и классификатор")
    test = modes.add_parser("test", help="Измерить точность")
    predict = modes.add_parser("predict", help="Определить класс изображения")
    for mode in (train, test, predict):
        mode.add_argument("--model", type=Path, required=True)
    for mode in (train, test):
        mode.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "Dataset",
                          help="Папка с выборками (по умолчанию Dataset рядом с main.py)")
    train.add_argument("--method", choices=["sift", "orb", "resnet18", "mobilenet"], default="sift")
    train.add_argument("--layer", help="ResNet-18: layer1 … layer4 (по умолчанию layer3). "
                                      "MobileNet: features.0 … features.12 (по умолчанию features целиком).")
    train.add_argument("--words", type=int, default=1024,
                       help="Количество визуальных слов (по умолчанию %(default)s)")
    train.add_argument("--classifier", choices=["svm", "forest"], default="svm")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, help="Сохранить график вместо открытия окна")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        {"train": run_train, "test": run_test, "predict": run_predict}[args.mode](args)
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
