import logging
from pathlib import Path
from pickle import UnpicklingError
from struct import error as StructError
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


CLASSIFIERS = ("svm", "logreg", "knn")
SEED = 42


class BagOfWords:
    # Older models use the default layer of their extractor.
    layer: str | None = None

    def __init__(self, method: str, classifier: str, layer: str | None = None):
        self.method = method
        self.layer = layer
        self.words = 256
        self.vocabulary = MiniBatchKMeans(
            n_clusters=self.words, batch_size=2048, n_init=3, random_state=SEED
        )
        if classifier == "svm":
            self.classifier = SVC(C=10, class_weight="balanced")
        elif classifier == "knn":
            self.classifier = KNeighborsClassifier(n_neighbors=3, weights="distance")
        elif classifier == "logreg":
            self.classifier = LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=SEED
            )
        else:
            raise ValueError(f"Unknown classifier: {classifier}")

    def fit(self, descriptor_sets: list[np.ndarray], labels: list[str]) -> None:
        if len(set(labels)) < 2:
            raise ValueError("Training requires readable images from at least two classes")
        self.fit_vocabulary(descriptor_sets)
        histograms = np.stack([self.histogram(rows) for rows in descriptor_sets])
        if isinstance(self.classifier, KNeighborsClassifier):
            self.classifier.set_params(n_neighbors=min(3, len(labels)))
        logging.info("Fitting %s on %d histograms", type(self.classifier).__name__, len(labels))
        self.classifier.fit(np.sqrt(histograms), labels)

    def fit_vocabulary(self, descriptor_sets: list[np.ndarray]) -> None:
        descriptors = np.concatenate(descriptor_sets)
        if len(descriptors) < self.words:
            raise ValueError(f"Vocabulary needs {self.words} descriptors, found {len(descriptors)}")

        max_descriptors = 50_000
        if len(descriptors) > max_descriptors:
            rng = np.random.default_rng(SEED)
            sample = rng.choice(len(descriptors), max_descriptors, replace=False)
            descriptors = descriptors[sample]
        logging.info("Fitting %d visual words on %d descriptors", self.words, len(descriptors))
        self.vocabulary.fit(descriptors)

    def histogram(self, descriptors: np.ndarray) -> np.ndarray:
        if len(descriptors) == 0:
            return np.zeros(self.words, dtype=np.float32)
        word_indices = self.vocabulary.predict(descriptors)
        counts = np.bincount(word_indices, minlength=self.words)
        return (counts / len(descriptors)).astype(np.float32)

    def predict(self, histograms: np.ndarray) -> np.ndarray:
        return self.classifier.predict(np.sqrt(histograms))

    def save_model(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A failed write should leave an existing model usable.
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp_path = Path(file.name)
        try:
            joblib.dump(self, temp_path, compress=3)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    @staticmethod
    def load_model(path: Path) -> "BagOfWords":
        try:
            model = joblib.load(path)
        except (
            EOFError, UnpicklingError, KeyError, StructError, ImportError, AttributeError,
        ) as exc:
            raise ValueError(f"Could not load model {path} ({type(exc).__name__})") from exc
        if not isinstance(model, BagOfWords):
            raise ValueError(f"Not a Bag of Words model: {path}")
        return model
