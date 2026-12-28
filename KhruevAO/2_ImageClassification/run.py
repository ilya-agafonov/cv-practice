"""Train, evaluate, or use an architecture classifier based on visual words."""

import argparse
import csv
import json
import logging
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from bow import BagOfWords
from data import ArchitectureDataLoader, read_image
from features import FeatureExtractor, METHODS


def cli_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "test", "predict"):
        sub = modes.add_parser(mode)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        sub.add_argument("--batch-size", type=int, default=32)
        if mode in ("train", "test"):
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--limit-per-class", type=int, default=0, help="0 uses the complete split")
        if mode == "train":
            sub.add_argument("--method", choices=METHODS, required=True)
            sub.add_argument(
                "--layer", help="Torchvision node for a CNN, or a DINOv2 block such as blocks.8"
            )
            sub.add_argument("--clusters", type=int, default=128)
            sub.add_argument("--seed", type=int, default=42)
        elif mode == "test":
            sub.add_argument("--report", type=Path)
            sub.add_argument("--predictions", type=Path)
        else:
            sub.add_argument("--image", type=Path, required=True)
            sub.add_argument("--histogram", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or getattr(args, "clusters", 2) < 2 or getattr(args, "limit_per_class", 0) < 0:
        parser.error("Require batch size >= 1, clusters >= 2 and limit per class >= 0.")
    if args.mode == "train" and args.layer is not None:
        if args.method in ("sift", "orb"):
            parser.error("--layer requires a neural feature extractor.")
    return args


def plot_histogram(axis, histogram):
    axis.bar(range(len(histogram)), histogram, width=1)
    axis.set(xlabel="Visual word", ylabel="Square root of relative frequency")


def visualize_with_histogram(image, label, histogram, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title(str(label))
    axes[0].axis("off")
    plot_histogram(axes[1], histogram)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def make_extractor(method, args, layer=None):
    extractor = FeatureExtractor.create(method, args.device, args.batch_size, layer=layer)
    logging.info("Method: %s, device: %s", method, getattr(extractor, "device", "cpu"))
    if layer is not None:
        logging.info("Feature layer: %s", layer)
    return extractor


def run_train(args):
    paths, labels = zip(*ArchitectureDataLoader(args.data).load("trainval", args.limit_per_class))
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two classes.")
    extractor = make_extractor(args.method, args, args.layer)
    model = BagOfWords(args.method, args.clusters, args.seed, layer=args.layer)
    model.fit(extractor, paths, labels)
    model.save_model(args.model)
    logging.info("Saved %s", args.model)


def run_test(args):
    model = BagOfWords.load_model(args.model)
    paths, labels = zip(*ArchitectureDataLoader(args.data).load("test", args.limit_per_class))
    unknown = set(labels) - set(model.classifier.classes_)
    if unknown:
        raise ValueError(f"Test contains classes absent from training: {sorted(unknown)}")
    predicted, _ = model.predict(make_extractor(model.method, args, model.layer), paths)
    report = {"method": model.method, "images": len(labels), "classes": len(set(labels)),
              "accuracy": accuracy_score(labels, predicted),
              "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0)}
    if model.layer is not None:
        report["layer"] = model.layer
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n", encoding="utf-8")
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "expected", "predicted"))
            writer.writerows(zip(paths, labels, predicted))


def run_predict(args):
    model = BagOfWords.load_model(args.model)
    predicted, histograms = model.predict(make_extractor(model.method, args, model.layer), [args.image])
    print(predicted[0])
    if args.histogram:
        visualize_with_histogram(read_image(args.image), predicted[0], histograms[0], args.histogram)


def main():
    args = cli_argument_parser()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    modes = {"train": run_train, "test": run_test, "predict": run_predict}
    try:
        with threadpool_limits(limits=2):
            modes[args.mode](args)
    except (OSError, ValueError, RuntimeError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
