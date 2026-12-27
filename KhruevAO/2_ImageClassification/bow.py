"""Visual vocabulary, histogram normalization, and linear classification."""

import logging
from pathlib import Path
from tempfile import TemporaryFile

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC


class BagOfWords:
    def __init__(self, method, clusters=128, seed=42, layer=None):
        self.method = method
        self.clusters = clusters
        self.seed = seed
        self.layer = layer

    def histogram(self, descriptors):
        counts = np.zeros(self.clusters, dtype=np.float32)
        if len(descriptors):
            words = self.vocabulary.predict(np.ascontiguousarray(descriptors))
            counts[:] = np.bincount(words, minlength=self.clusters)
            counts /= counts.sum()
            np.sqrt(counts, out=counts)
        return counts

    def fit(self, extractor, paths, labels):
        rng = np.random.default_rng(self.seed)
        # Sample vocabulary images without loading every descriptor matrix into RAM.
        chosen = set(rng.choice(len(paths), min(len(paths), 1000), replace=False))
        sample = []
        with TemporaryFile() as cache:
            for index, descriptors in enumerate(extractor.detect_and_compute(paths)):
                np.save(cache, descriptors, allow_pickle=False)
                if index in chosen and len(descriptors):
                    rows = rng.choice(len(descriptors), min(len(descriptors), 48), replace=False)
                    sample.append(descriptors[rows])
                if (index + 1) % 250 == 0:
                    logging.info("Train descriptors: %d/%d", index + 1, len(paths))
            if sum(map(len, sample)) < self.clusters:
                raise ValueError("Too few descriptors for the requested vocabulary size. Reduce --clusters.")
            logging.info("Fitting %d visual words", self.clusters)
            self.vocabulary = MiniBatchKMeans(
                n_clusters=self.clusters, random_state=self.seed, n_init=3, batch_size=1024
            ).fit(np.concatenate(sample))
            cache.seek(0)
            histograms = np.stack([self.histogram(np.load(cache, allow_pickle=False)) for _ in paths])
        self.classifier = LinearSVC(dual="auto", random_state=self.seed, class_weight="balanced")
        self.classifier.fit(histograms, labels)

    def predict(self, extractor, paths):
        histograms = []
        for index, matrix in enumerate(extractor.detect_and_compute(paths), 1):
            histograms.append(self.histogram(matrix))
            if index % 250 == 0:
                logging.info("Test descriptors: %d/%d", index, len(paths))
        histograms = np.stack(histograms)
        return self.classifier.predict(histograms), histograms

    def save_model(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        joblib.dump({"method": self.method, "clusters": self.clusters, "seed": self.seed,
                     "vocabulary": self.vocabulary, "classifier": self.classifier,
                     "layer": self.layer}, temporary)
        temporary.replace(path)

    @classmethod
    def load_model(cls, path):
        state = joblib.load(path)
        model = cls(state["method"], state["clusters"], state["seed"], layer=state.get("layer"))
        model.vocabulary = state["vocabulary"]
        model.classifier = state["classifier"]
        return model
