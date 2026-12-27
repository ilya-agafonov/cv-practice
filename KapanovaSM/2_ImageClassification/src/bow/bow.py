"""Мешок визуальных слов: словарь (K-средних), BoW-гистограммы и классификатор.
    bow = BagOfWords(extractor=..., vocab_size=..., classifier=...)
    bow.train_from_paths(paths, labels)   # потоковый режим (рекомендуется)
    bow.predict(image_bgr) -> str
    bow.save_model(path)
    bow.load_model(path)
    bow._image_to_histogram(image_bgr)    # для визуализации
"""

import gc
import logging
import time
from typing import List, Optional, Sequence

import cv2
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from ..extractors import FeatureExtractor

logger = logging.getLogger(__name__)

CLASSIFIERS = {
    "svm": lambda seed: make_pipeline(
        StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
    ),
    "linear_svm": lambda seed: make_pipeline(
        StandardScaler(), LinearSVC(C=0.1, random_state=seed, max_iter=5000)
    ),
    "logreg": lambda seed: make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
    ),
    "rf": lambda seed: RandomForestClassifier(
        n_estimators=500, n_jobs=-1, random_state=seed
    ),
    "knn": lambda seed: KNeighborsClassifier(n_neighbors=5),
}


class BagOfWords:
    """Модель «мешок визуальных слов»."""

    def __init__(
        self,
        extractor: Optional[FeatureExtractor] = None,
        vocab_size: int = 200,
        classifier: str = "svm",
        max_descriptors: int = 200_000,
        random_state: int = 42,
        n_clusters: Optional[int] = None,
        extractor_name: Optional[str] = None,
    ):
        if n_clusters is not None:
            vocab_size = n_clusters
        if extractor is None:
            extractor = FeatureExtractor.create(extractor_name or "sift")
        if classifier not in CLASSIFIERS:
            raise ValueError(
                f"Неизвестный классификатор '{classifier}'. Доступны: {sorted(CLASSIFIERS)}"
            )

        self.extractor = extractor
        self.vocab_size = int(vocab_size) #K — число визуальных слов
        self.classifier_name = classifier
        self.max_descriptors = int(max_descriptors) #лимит для k-mean
        self.random_state = int(random_state)

        self.vocabulary: Optional[np.ndarray] = None #словарь
        self.classifier = None #обученный классификатор
        self.class_names: Optional[List[str]] = None
        self.is_fitted = False #флаг «модель обучена». Проверяется в predict/save_model.

    # ---------- словарь ----------
    # строит словарь визуальных слов — матрицу K×D — через k-means по дескрипторам всех обучающих картинок.
    #длина одного дескриптора D
    def build_vocabulary(self, descriptor_list: Sequence[np.ndarray]) -> np.ndarray:
        #фильтрация — отбрасываем None и пустые (битые картинки).
        nonempty = [d for d in descriptor_list if d is not None and len(d) > 0]
        if not nonempty:
            raise ValueError(
                "Не найдено ни одного дескриптора для построения словаря. "
                "Проверьте экстрактор и входные изображения."
            )
        dims = nonempty[0].shape[1] #D — длина дескриптора (одинакова для метода)
        #склейка — все дескрипторы в одну матрицу (ΣN)×D
        all_descriptors = np.vstack(nonempty).astype(np.float32)  # объединяет массивы по вертикали
        
        #подвыборка — если > max_descriptors (200k), случайная с фиксированным seed (воспроизводимо).
        # зачем — k-means на миллионах векторов долгий и тяжёлый по памяти.
        rng = np.random.default_rng(self.random_state)
        if len(all_descriptors) > self.max_descriptors:
            idx = rng.choice(len(all_descriptors), self.max_descriptors, replace=False)
            all_descriptors = all_descriptors[idx]

        logger.info(
            "K-средних: %d дескрипторов размерности %d, K=%d",
            len(all_descriptors), dims, self.vocab_size,
        )
        print(
            f"[BoW] словарь: {len(all_descriptors)} дескрипторов, D={dims}, K={self.vocab_size}",
            flush=True,
        )

        if len(all_descriptors) < self.vocab_size:
            raise ValueError(
                f"Дескрипторов для словаря ({len(all_descriptors)}) меньше, "
                f"чем размер словаря K={self.vocab_size}. Уменьшите --clusters "
                f"или увеличьте число изображений / --max-descriptors."
            )

        start = time.perf_counter()
        # k-means: группирует дескрипторы в K кластеров = число визуальных слов. Центр кластера — покомпонентное среднее дескрипторов кластера.
        clustering = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            batch_size=1024,
            n_init=3,
            max_iter=100,
            max_no_improvement=10,
            random_state=self.random_state,
            verbose=0,
        )
        clustering.fit(all_descriptors)
        #Сохранить центры = словарь — центры кластеров K×D. Каждый центр = усреднённый «типичный» дескриптор = визуальное слово.
        self.vocabulary = clustering.cluster_centers_.astype(np.float32)
        elapsed = time.perf_counter() - start
        print(f"[BoW] словарь построен за {elapsed:.1f} с", flush=True)
        logger.info("MiniBatchKMeans: %.1f с", elapsed)
        return self.vocabulary

    # ---------- гистограммы ----------
    # для каждого дескриптора находит ближайшее слово словаря, считает частоты попаданий в каждое слово и нормирует
    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray: 
        if self.vocabulary is None:
            raise RuntimeError("Словарь не построен")
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)
        d = descriptors.astype(np.float32)
        # имеем d и self.vocabulary — словарь, форма K×D (K визуальных слов, каждое длины D).
        #  для каждого из N дескрипторов найти ближайшее из K слов
        distances = (
            np.sum(self.vocabulary ** 2, axis=1)[None, :]
            - 2.0 * d @ self.vocabulary.T
        )

        # для каждой строки (дескриптора) берём индекс минимального значения по столбцам (словам)
        words = np.argmin(distances, axis=1) #ближайшее слово — argmin по строке → N индексов (0..K−1)

        #частоты — bincount считает, сколько раз каждый индекс встретился → длина K.
        hist = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
        s = hist.sum() 
        #нормировка 
        return hist / s if s > 0 else hist #Картинки с разным N (числом дескр-в) становятся сопоставимыми.

    #обёртка — список дескрипторов → матрица M×K M картинок, K признаков
    def compute_histograms(self, descriptor_list: Sequence[np.ndarray]) -> np.ndarray:
        return np.vstack([self.compute_histogram(d) for d in descriptor_list])

    def _image_to_histogram(self, image: np.ndarray) -> np.ndarray:
        """BoW-гистограмма для одного BGR-изображения (для визуализации)."""
        _, desc = self.extractor.detect_and_compute(image)
        return self.compute_histogram(desc)

    # ---------- обучение ----------

    def fit_classifier(
        self,
        histograms: np.ndarray,
        labels: np.ndarray,
        class_names: Sequence[str],
    ) -> None:
        self.class_names = list(class_names)
        logger.info(
            "Обучение классификатора '%s' на %d гистограммах (%d классов)",
            self.classifier_name, len(histograms), len(self.class_names),
        )
        #создание — экземпляр из CLASSIFIERS по имени.
        self.classifier = CLASSIFIERS[self.classifier_name](self.random_state)
        #обучение — fit(H, y): H = M×K (гистограммы), y = индексы классов.
        self.classifier.fit(histograms, np.asarray(labels)) #преобразует входные данные в массив
        self.is_fitted = True

    def _labels_to_y(self, raw_labels: Sequence): #он переводит метки классов (строки вроде "eiffel_tower", "big_ben") в числовые индексы
        raw = list(raw_labels) 
        if all(isinstance(x, (int, np.integer)) for x in raw):
            #Зачем сортировка уникальных классов: чтобы порядок классов был детерминированным. Без сортировки порядок зависел бы от порядка файлов — при повторном обучении индексы могли бы соответствовать разным классам, и модель «сломалась» бы.
            class_names = sorted({int(x) for x in raw})
            name_to_idx = {n: i for i, n in enumerate(class_names)} #Построить словарь «имя → индекс»
            y = np.array([name_to_idx[int(l)] for l in raw], dtype=np.int64) #Для каждой исходной метки берём её индекс:
            return y, [str(c) for c in class_names]
        else:
            class_names = sorted({str(x) for x in raw})
            name_to_idx = {n: i for i, n in enumerate(class_names)}
            y = np.array([name_to_idx[str(l)] for l in raw], dtype=np.int64)
            return y, class_names #y — числовые метки для classifier.fit;
            #class_names — список имён по порядку индексов

    def _fit_from_descriptors(self, descriptors, labels): # общая логика обучения
        # связывает все шаги обучения в одну цепочку.
        # Почему отдельный метод: его вызывают и train, и train_from_paths. Они отличаются только способом получения дескрипторов
        print("[BoW] строю словарь", flush=True)
        t0 = time.perf_counter()
        # k-means по всем дескрипторам → словарь K×D в self.vocabulary.
        self.build_vocabulary(descriptors) #k-means по всем дескрипторам → словарь K×D в self.vocabulary.
        logger.info("Словарь: %.1f с", time.perf_counter() - t0)

        print("[BoW] считаю гистограммы", flush=True)
        t0 = time.perf_counter()
        hists = [self.compute_histogram(d) for d in descriptors]
        # шаг 2: матрица гистограмм M
        H = np.vstack(hists) 
        del hists
        logger.info("Гистограммы: %.1f с (матрица %s)", time.perf_counter() - t0, H.shape)
        # шаг 3: метки → индексы
        y, class_names = self._labels_to_y(labels)
        self.class_names = class_names

        print(f"[BoW] обучаю {self.classifier_name} на {H.shape[0]} x {H.shape[1]}", flush=True)
        t0 = time.perf_counter()
        # шаг 4: обучение классификатора
        self.fit_classifier(H, y, class_names)
        logger.info("Классификатор: %.1f с", time.perf_counter() - t0)
        print("[BoW] обучение завершено", flush=True)
        logger.info("Модель обучена: %d объектов, %d признаков", *H.shape)


    def train_from_paths(self, image_paths: Sequence, labels: Sequence[str]) -> None:
        """Потоковое обучение: читает изображения по одному, не держит их в памяти."""
        from ..data import read_image

        if len(image_paths) != len(labels):
            raise ValueError("Число путей и меток не совпадает")
        if not image_paths:
            raise ValueError("Пустая обучающая выборка")

        total = len(image_paths)
        print(f"[BoW] старт обучения (потоково): {total} изображений", flush=True)
        descriptors = []
        skipped = 0
        t0 = time.perf_counter()
        for i, path in enumerate(image_paths, 1):
            if i % 50 == 0 or i == total:
                print(f"[BoW] дескрипторы: {i}/{total}", flush=True)
            img_rgb = read_image(path)
            if img_rgb is None:
                skipped += 1
                descriptors.append(np.empty((0, 0), dtype=np.float32))
                continue
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            # detect_and_compute возвращает (keypoints, descriptors);
            #_ — ключевые точки не нужны, пропускаем;
            # desc — матрица N×D (дескрипторы).
            _, desc = self.extractor.detect_and_compute(img_bgr)
            descriptors.append(desc if desc is not None else np.empty((0, 0), dtype=np.float32))
            del img_rgb, img_bgr
            if i % 100 == 0:
                gc.collect()

        logger.info(
            "Дескрипторы: %.1f с, пропущено битых: %d",
            time.perf_counter() - t0, skipped,
        )
        # Передаём накопленные дескрипторы в общую логику обучения:
        self._fit_from_descriptors(descriptors, labels)
        del descriptors
        gc.collect()

    # ---------- предсказание ----------

    def predict_histograms(self, histograms: np.ndarray) -> np.ndarray:
        if not self.is_fitted: #проверка is_fitted + classifier.predict. 
            raise RuntimeError("Модель не обучена")
        return self.classifier.predict(histograms)

    def predict(self, image_bgr: np.ndarray) -> str:
        """Предсказание класса для одного BGR-изображения."""
        #шаг 1: картинка → дескрипторы
        #detect_and_compute возвращает два значения: (keypoints, descriptors).
        # _ — «не нужны ключевые точки, пропускаю».
        #desc — матрица дескрипторов N×D (N дескрипторов длины D).
        if not self.is_fitted:
            raise ValueError("Модель не обучена — вызовите train() или load_model()")
        _, desc = self.extractor.detect_and_compute(image_bgr)
        #Шаг 2: дескрипторы → гистограмма
        #Для каждого дескриптора — ближайшее слово из словаря. Считаются частоты → нормировка.
        #  Результат: вектор длины K (гистограмма).
        hist = self.compute_histogram(desc)
        # Шаг 3: гистограмма → классификатор
        idx = int(self.predict_histograms(hist[None, :])[0])
        # индекс → имя класса
        return str(self.class_names[idx])

    # ---------- сохранение / загрузка ----------

    def save_model(self, path: str) -> None:
        if not self.is_fitted:
            raise RuntimeError("Нельзя сохранить необученную модель")
        state = {
            "format_version": 2,
            "extractor_name": self.extractor.name,
            "extractor_params": self.extractor.get_params(),
            "vocab_size": self.vocab_size,
            "classifier_name": self.classifier_name,
            "max_descriptors": self.max_descriptors,
            "random_state": self.random_state,
            "vocabulary": self.vocabulary,
            "classifier": self.classifier,
            "class_names": self.class_names,
        }
        joblib.dump(state, path)
        logger.info("Модель сохранена: %s", path)

    def load_model(self, path: str) -> None:
        state = joblib.load(path)
        if state.get("format_version") != 2:
            raise ValueError("Устаревший формат модели: переобучите модель")
        # Пересоздаёт экстрактор через FeatureExtractor.create(name, **params) — тот же самый, что при обучении
        self.extractor = FeatureExtractor.create(
            state["extractor_name"], **state["extractor_params"]
        ) 
        #Восстанавливает все поля:
        self.vocab_size = state["vocab_size"]
        self.classifier_name = state["classifier_name"]
        self.max_descriptors = state["max_descriptors"]
        self.random_state = state["random_state"]
        self.vocabulary = state["vocabulary"]
        self.classifier = state["classifier"]
        self.class_names = list(state["class_names"])
        self.is_fitted = True
        logger.info(
            "Модель загружена: %s (экстрактор %s, K=%d, классов=%d)",
            path, self.extractor.name, self.vocab_size, len(self.class_names),
        )
