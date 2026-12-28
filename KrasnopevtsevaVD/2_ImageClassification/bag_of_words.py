from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise_distances
from sklearn.svm import SVC

from feature_extractors import FeatureExtractor

logger = logging.getLogger(__name__)


class BagOfWords:

    def __init__(
        self,
        vocab_size: int = 300,
        max_descriptors: int = 150_000,
        random_state: int = 42,
        classifier_type: str = "rf",
    ):
        self.vocab_size = int(vocab_size)
        self.max_descriptors = int(max_descriptors)
        self.random_state = int(random_state)
        self.classifier_type = classifier_type

        self.vocabulary: np.ndarray | None = None      # (K, d)
        self.classifier = None
        self.class_names: list[str] = []
        self.extractor_params: dict = {}
        self.descriptor_size: int | None = None

    # словарь
    def build_vocabulary(self, descriptors_list: list[np.ndarray]) -> np.ndarray:

        non_empty = [d for d in descriptors_list if d.size > 0]
        if not non_empty:
            raise ValueError("Нет дескрипторов для построения словаря")

        all_desc = np.vstack(non_empty)
        if all_desc.shape[1] != non_empty[0].shape[1]:
            raise ValueError("Разная размерность дескрипторов — нельзя смешивать экстракторы")

        n = all_desc.shape[0]
        if n > self.max_descriptors:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(n, size=self.max_descriptors, replace=False)
            all_desc = all_desc[idx]
            logger.info("Подвыборка дескрипторов: %d -> %d", n, self.max_descriptors)

        k = min(self.vocab_size, all_desc.shape[0])
        if k < self.vocab_size:
            logger.warning(
                "Дескрипторов меньше, чем vocab_size: K=%d вместо %d",
                k, self.vocab_size,
            )

        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=4096,
            n_init=3,
            random_state=self.random_state,
        )
        kmeans.fit(all_desc)
        self.vocabulary = kmeans.cluster_centers_.astype(np.float32)
        self.descriptor_size = int(self.vocabulary.shape[1])
        logger.info("Словарь построен: K=%d, d=%d", self.vocabulary.shape[0], self.descriptor_size)
        return self.vocabulary

    # гистограмма
    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:

        if self.vocabulary is None:
            raise RuntimeError("Словарь не построен")
        k = self.vocabulary.shape[0]
        if descriptors.size == 0:
            return np.zeros(k, dtype=np.float32)

        # (N, K) расстояний; argmin по K
        dists = pairwise_distances(descriptors, self.vocabulary, metric="euclidean")
        words = dists.argmin(axis=1)
        hist = np.bincount(words, minlength=k).astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    def compute_histograms(self, descriptors_list: list[np.ndarray]) -> np.ndarray:
        """Пакетно: (n_images, K)."""
        return np.vstack([self.compute_histogram(d) for d in descriptors_list])

    # классификатор
    def _make_classifier(self):
        if self.classifier_type == "rf":
            return RandomForestClassifier(
                n_estimators=500, random_state=self.random_state, n_jobs=-1
            )
        if self.classifier_type == "svm":
            return SVC(kernel="rbf", probability=True, random_state=self.random_state)
        raise ValueError(f"Неизвестный классификатор: {self.classifier_type!r}")

    def train(self, histograms: np.ndarray, labels: np.ndarray) -> None:
        self.classifier = self._make_classifier()
        self.classifier.fit(histograms, labels)
        logger.info("Классификатор обучен: %s", type(self.classifier).__name__)

    def predict(self, histogram: np.ndarray) -> int:
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен")
        x = histogram.reshape(1, -1)
        return int(self.classifier.predict(x)[0])

    def predict_scores(self, histogram: np.ndarray) -> np.ndarray:
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен")
        x = histogram.reshape(1, -1)
        if hasattr(self.classifier, "predict_proba"):
            return self.classifier.predict_proba(x)[0]
        pred = int(self.classifier.predict(x)[0])
        scores = np.zeros(len(self.class_names), dtype=np.float32)
        scores[pred] = 1.0
        return scores

    # save/load
    def save_model(self, path: str | Path) -> None:
        if self.vocabulary is None or self.classifier is None:
            raise RuntimeError("Нечего сохранять: словарь или классификатор не готовы")
        payload = {
            "vocabulary": self.vocabulary,
            "classifier": self.classifier,
            "class_names": self.class_names,
            "extractor_params": self.extractor_params,
            "descriptor_size": self.descriptor_size,
            "vocab_size": self.vocab_size,
            "classifier_type": self.classifier_type,
            "random_state": self.random_state,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        logger.info("Модель сохранена: %s", path)

    @classmethod
    def load_model(cls, path: str | Path) -> "BagOfWords":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Модель не найдена: {path}")
        payload = joblib.load(path)
        obj = cls(
            vocab_size=payload.get("vocab_size", 300),
            classifier_type=payload.get("classifier_type", "rf"),
            random_state=payload.get("random_state", 42),
        )
        obj.vocabulary = payload["vocabulary"]
        obj.classifier = payload["classifier"]
        obj.class_names = payload.get("class_names", [])
        obj.extractor_params = payload.get("extractor_params", {})
        obj.descriptor_size = payload.get("descriptor_size")
        logger.info("Модель загружена: %s (K=%d, d=%s)",
                    path, obj.vocabulary.shape[0], obj.descriptor_size)
        return obj


def extract_all(
    extractor: FeatureExtractor,
    samples: Iterable,
    log_every: int = 50,
) -> list[np.ndarray]:
    from utils import read_image

    samples = list(samples)
    out: list[np.ndarray] = []
    for i, s in enumerate(samples, 1):
        img = read_image(s.path)
        desc = extractor.detect_and_compute(img)
        out.append(desc)
        if i % log_every == 0 or i == len(samples):
            logger.info("Дескрипторы: %d/%d", i, len(samples))
    return out