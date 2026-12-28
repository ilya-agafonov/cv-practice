import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from bow import CLASSIFIERS, BagOfWords
from dataset import LandmarkDataLoader, decoded_samples, read_image
from extractors import EXTRACTORS, FeatureExtractor


HISTOGRAM_PATH = Path(__file__).resolve().parent / "artifacts" / "histogram.png"


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify landmarks with visual words")
    modes = parser.add_subparsers(dest="mode", required=True)

    train = modes.add_parser("train", help="Train a vocabulary and classifier on trainval")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--extractor", choices=EXTRACTORS, default="sift")
    train.add_argument(
        "--layer", help="ResNet-18: layer1 to layer4 (default layer4). "
                        "MobileNetV3 Small: features.0 to features.12 (default features)."
    )
    train.add_argument("--classifier", choices=CLASSIFIERS, default="svm")

    test = modes.add_parser("test", help="Measure accuracy on the test split")
    test.add_argument("--dataset", type=Path, required=True)
    test.add_argument("--model", type=Path, required=True)

    predict = modes.add_parser("predict", help="Predict the class of one image")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)

    return parser.parse_args()


def run_train(args: argparse.Namespace) -> None:
    extractor = FeatureExtractor.create(args.extractor, args.layer)
    samples = LandmarkDataLoader(args.dataset).load("trainval")
    logging.info("Found %d training images", len(samples))
    model = BagOfWords(args.extractor, args.classifier, extractor.layer)
    descriptor_sets = []
    labels = []
    for image, label in decoded_samples(samples):
        descriptor_sets.append(extractor.detect_and_compute(image))
        labels.append(label)

    model.fit(descriptor_sets, labels)
    model.save_model(args.model)
    logging.info("Saved model to %s", args.model)


def run_test(args: argparse.Namespace) -> None:
    model = BagOfWords.load_model(args.model)
    samples = LandmarkDataLoader(args.dataset).load("test")
    logging.info("Found %d test images", len(samples))
    extractor = FeatureExtractor.create(model.method, model.layer)
    histograms = []
    labels = []
    for image, label in decoded_samples(samples):
        descriptors = extractor.detect_and_compute(image)
        histograms.append(model.histogram(descriptors))
        labels.append(label)

    predictions = model.predict(np.stack(histograms))
    correct = np.count_nonzero(predictions == labels)
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    print(f"Test accuracy: {correct / len(labels):.2%} ({correct}/{len(labels)})")
    print(f"Test macro-F1: {macro_f1:.4f}")


def run_predict(args: argparse.Namespace) -> None:
    from visualization import visualize_image_with_histogram

    model = BagOfWords.load_model(args.model)
    image = read_image(args.image)
    if HISTOGRAM_PATH.exists():
        for source in (args.image, args.model):
            if HISTOGRAM_PATH.samefile(source):
                raise ValueError(f"Histogram output would overwrite {source}")
    extractor = FeatureExtractor.create(model.method, model.layer)
    descriptors = extractor.detect_and_compute(image)
    histogram = model.histogram(descriptors)
    label = model.predict(histogram.reshape(1, -1))[0]
    visualize_image_with_histogram(image, histogram, label, HISTOGRAM_PATH)
    print(label)
    logging.info("Saved visualization to %s", HISTOGRAM_PATH)


def main() -> int:
    args = cli_argument_parser()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(4)
    try:
        with threadpool_limits(limits=4):
            if args.mode == "train":
                run_train(args)
            elif args.mode == "test":
                run_test(args)
            else:
                run_predict(args)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
