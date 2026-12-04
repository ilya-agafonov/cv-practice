"""Bag of Words: словарь визуальных слов, гистограммы и классификатор."""

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from data import read_image
from extractors import FeatureExtractor
from utils import ensure_dir

logger = logging.getLogger(__name__)

CLASSIFIERS = ("svm", "random_forest", "logreg")


def _build_classifier(name: str, seed: int) -> Pipeline:
    """Создаёт классификатор в обёртке со стандартизацией признаков."""
    if name == "svm":
        estimator = LinearSVC(
            C=1.0,
            class_weight=None,
            max_iter=5000,
            random_state=seed,
        )
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            n_jobs=-1,
            random_state=seed,
            class_weight=None,
        )
    elif name == "logreg":
        estimator = LogisticRegression(
            max_iter=2000,
            random_state=seed,
        )
    else:
        raise ValueError(
            f"Неизвестный классификатор: {name}. "
            f"Доступны: {', '.join(CLASSIFIERS)}"
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


class BagOfWords:
    """Классификатор на основе мешка визуальных слов."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        vocab_size: int = 500,
        classifier: str = "svm",
        seed: int = 42,
        sqrt_hist: bool = True,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size должен быть не меньше 2")
        if classifier not in CLASSIFIERS:
            raise ValueError(
                f"Неизвестный классификатор: {classifier}. "
                f"Доступны: {', '.join(CLASSIFIERS)}"
            )

        self.extractor = extractor
        self.vocab_size = int(vocab_size)
        self.classifier_name = classifier
        self.seed = seed
        self.sqrt_hist = sqrt_hist

        self.kmeans: MiniBatchKMeans | None = None
        self.classifier: Pipeline | None = None
        self.class_names: list[str] = []

    def build_vocabulary(self, descriptors: np.ndarray) -> None:
        """Строит словарь визуальных слов через MiniBatchKMeans."""
        descriptors = np.asarray(descriptors, dtype=np.float32)
        if descriptors.ndim != 2 or descriptors.shape[0] == 0:
            raise ValueError(
                "Для построения словаря нужен непустой массив дескрипторов N x D"
            )

        n_clusters = min(self.vocab_size, descriptors.shape[0])
        if n_clusters < 2:
            raise ValueError(
                "Недостаточно дескрипторов для построения словаря (нужно хотя бы 2)"
            )
        if n_clusters != self.vocab_size:
            logger.warning(
                "Дескрипторов меньше, чем слов: vocab_size уменьшен с %d до %d",
                self.vocab_size,
                n_clusters,
            )
            self.vocab_size = n_clusters

        logger.info(
            "K-средних: %d дескрипторов размерности %d, словарь из %d слов",
            descriptors.shape[0],
            descriptors.shape[1],
            self.vocab_size,
        )
        batch_size = max(32, descriptors.shape[0] // 10)
        batch_size = min(4096, max(batch_size, self.vocab_size))
        batch_size = min(batch_size, descriptors.shape[0])
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            batch_size=batch_size,
            n_init=3,
            max_iter=100,
            random_state=self.seed,
            reassignment_ratio=0.01,
        )
        self.kmeans.fit(descriptors)
        logger.info("Словарь визуальных слов построен")

    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Строит нормализованную BoW-гистограмму для одного изображения."""
        if self.kmeans is None:
            raise RuntimeError("Сначала нужно построить словарь (build_vocabulary)")

        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)

        descriptors = np.asarray(descriptors, dtype=np.float32)
        word_indices = self.kmeans.predict(descriptors)
        histogram = np.bincount(
            word_indices, minlength=self.vocab_size
        ).astype(np.float32)

        total = histogram.sum()
        if total > 0:
            histogram /= total
        if self.sqrt_hist:
            histogram = np.sqrt(histogram)
        return histogram

    def compute_histograms(
        self,
        paths: list[Path],
        log_every: int = 100,
    ) -> np.ndarray:
        """Строит матрицу гистограмм для списка изображений."""
        if self.kmeans is None:
            raise RuntimeError("Сначала нужно построить словарь (build_vocabulary)")

        histograms = np.zeros((len(paths), self.vocab_size), dtype=np.float32)
        failed = 0
        for index, path in enumerate(paths, start=1):
            try:
                image = read_image(path)
                descriptors = self.extractor.detect_and_compute(image)
                histograms[index - 1] = self.compute_histogram(descriptors)
            except Exception as error:  # noqa: BLE001 - хотим продолжить обработку
                failed += 1
                logger.warning("Не удалось обработать %s: %s", path, error)

            if index % log_every == 0 or index == len(paths):
                logger.info("Гистограммы: %d/%d изображений", index, len(paths))

        if failed:
            logger.warning(
                "Не удалось обработать %d из %d изображений", failed, len(paths)
            )
        return histograms

    def train(
        self,
        histograms: np.ndarray,
        labels: np.ndarray,
        class_names: list[str],
    ) -> None:
        """Обучает выбранный классификатор на BoW-гистограммах."""
        if histograms.shape[0] != len(labels):
            raise ValueError("Количество гистограмм и меток не совпадает")
        if histograms.shape[0] == 0:
            raise ValueError("Пустая обучающая выборка")

        self.class_names = list(class_names)
        self.classifier = _build_classifier(self.classifier_name, self.seed)
        logger.info(
            "Обучение классификатора %s на %d примерах, %d классов",
            self.classifier_name,
            histograms.shape[0],
            len(self.class_names),
        )
        self.classifier.fit(histograms, labels)
        logger.info("Классификатор обучен")

    def predict_histograms(self, histograms: np.ndarray) -> np.ndarray:
        """Предсказывает числовые метки для матрицы гистограмм."""
        if self.classifier is None:
            raise RuntimeError("Сначала нужно обучить классификатор")
        return self.classifier.predict(histograms).astype(np.int64)

    def predict_histogram(self, histogram: np.ndarray) -> str:
        """Предсказывает название класса для одной гистограммы."""
        if self.classifier is None:
            raise RuntimeError("Сначала нужно обучить классификатор")
        predicted = int(self.classifier.predict(histogram.reshape(1, -1))[0])
        return self.class_names[predicted]

    def decision_scores(self, histogram: np.ndarray) -> np.ndarray | None:
        """Возвращает scores классификатора для top-k вывода."""
        if self.classifier is None:
            return None
        features = histogram.reshape(1, -1)

        # Важно: используем методы Pipeline, а не финального estimator,
        # иначе не применяется StandardScaler из предыдущего шага.
        if hasattr(self.classifier, "predict_proba"):
            return np.asarray(
                self.classifier.predict_proba(features)[0], dtype=np.float32
            )
        if hasattr(self.classifier, "decision_function"):
            scores = np.asarray(
                self.classifier.decision_function(features), dtype=np.float32
            ).ravel()
            if scores.size == 1:
                scores = np.array([-scores[0], scores[0]], dtype=np.float32)
            return scores
        return None

    def predict_top_k(
        self,
        histogram: np.ndarray,
        k: int = 5,
    ) -> tuple[str, list[tuple[str, float]]]:
        """Возвращает предсказание и top-k классов со scores."""
        predicted = self.predict_histogram(histogram)
        scores = self.decision_scores(histogram)
        if scores is None or self.classifier is None:
            return predicted, [(predicted, 1.0)]

        classes = np.asarray(self.classifier.classes_)
        if scores.size != classes.size:
            return predicted, [(predicted, float(scores.max()))]

        order = np.argsort(scores)[::-1][: max(1, k)]
        top = [
            (self.class_names[int(classes[index])], float(scores[index]))
            for index in order
        ]
        return predicted, top

    def predict(self, image: np.ndarray) -> str:
        """Извлекает дескрипторы из изображения и предсказывает класс."""
        descriptors = self.extractor.detect_and_compute(image)
        histogram = self.compute_histogram(descriptors)
        return self.predict_histogram(histogram)

    def save_model(self, path: str | Path, metadata: dict | None = None) -> None:
        """Сохраняет словарь, классификатор и конфигурацию экстрактора."""
        if self.kmeans is None or self.classifier is None:
            raise RuntimeError("Нельзя сохранить необученную модель")

        payload = {
            "format_version": 1,
            "extractor": {
                "name": self.extractor.name,
                "params": self.extractor.get_params(),
            },
            "vocab_size": self.vocab_size,
            "classifier_name": self.classifier_name,
            "sqrt_hist": self.sqrt_hist,
            "seed": self.seed,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
            "class_names": self.class_names,
            "metadata": metadata or {},
        }
        ensure_dir(Path(path).parent)
        joblib.dump(payload, path, compress=3)
        logger.info("Модель сохранена: %s", path)

    @classmethod
    def load_model(cls, path: str | Path) -> "BagOfWords":
        """Загружает модель и восстанавливает экстрактор по конфигурации."""
        payload = joblib.load(path)

        extractor_params = dict(payload["extractor"]["params"])
        if extractor_params.get("device") == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    extractor_params["device"] = "auto"
            except ImportError:
                extractor_params["device"] = "cpu"

        extractor = FeatureExtractor.create(
            payload["extractor"]["name"], **extractor_params
        )
        model = cls(
            extractor=extractor,
            vocab_size=payload["vocab_size"],
            classifier=payload["classifier_name"],
            seed=payload["seed"],
            sqrt_hist=payload["sqrt_hist"],
        )
        model.kmeans = payload["kmeans"]
        model.classifier = payload["classifier"]
        model.class_names = list(payload["class_names"])
        model.vocab_size = int(payload["vocab_size"])
        logger.info(
            "Модель загружена: %s (экстрактор %s, словарь %d, классов %d)",
            path,
            extractor.name,
            model.vocab_size,
            len(model.class_names),
        )
        return model
