"""построение словаря визуальных слов, гистограмм и обучение классификаторов."""

import logging
import time

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from transform_image import FeatureExtractor

# фабрики классификаторов по строковому имени с фиксацией random_state
CLASSIFIERS = {
    "svm": lambda seed: make_pipeline(
        StandardScaler(), SVC(kernel="rbf", C=10, random_state=seed)
    ),
    "logreg": lambda seed: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
    ),
    "rf": lambda seed: RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=seed
    ),
}

logger = logging.getLogger(__name__)

class BoW():



    def __init__(
        self,
        extractor: str,
        vocab_size: int = 200,
        max_descriptors: int = 200_000,
        classifier: str = "svm",
        random_state: int = 42,
    ):
        """инициализирует модель bag-of-visual-words и заданные параметры пайплайна.

        Args:
            extractor (str): имя экстрактора признаков (например, sift, kaze, resnet50).
            vocab_size (int): число визуальных слов в словаре (не меньше 2).
            max_descriptors (int): максимальное число дескрипторов для обучения k-means.
            classifier (str): имя классификатора из реестра CLASSIFIERS.
            random_state (int): seed для воспроизводимости кластеризации и обучения.

        Raises:
            ValueError: если vocab_size меньше 2 или указан неизвестный классификатор.
        """

        if vocab_size < 2:
            raise ValueError("vocab_size должен быть >= 2")
        if classifier not in CLASSIFIERS:
            raise ValueError(
                f"Неизвестный классификатор {classifier!r}. "
                f"Доступны: {sorted(CLASSIFIERS)}"
            )

        # сохраняем имя экстрактора отдельно от объекта для сериализации и кэширования
        self.extractor_name = extractor
        self.extractor = FeatureExtractor.create(extractor)

        self.vocab_size = vocab_size
        self.max_descriptors = max_descriptors
        self.classifier_name = classifier
        self.random_state = random_state

        # атрибуты состояния заполняются на этапах построения словаря и обучения
        self._descriptors_size: int | None = None
        self._cluster_centers: np.ndarray | None = None
        self.kmeans: MiniBatchKMeans | None = None
        self.classifier = None
        self._label_encoder: LabelEncoder | None = None
        self._class_names: list[str] | None = None


    def build_vocabulary(self, descriptor_list: list[np.ndarray]) -> np.ndarray:
        """строит словарь визуальных слов с помощью кластеризации minibatchkmeans.

        Args:
            descriptor_list (list[np.ndarray]): список матриц дескрипторов (N_i, D) для каждого изображения.

        Raises:
            ValueError: если нет непустых дескрипторов или их общее число меньше vocab_size.

        Returns:
            np.ndarray: матрица прототипов кластеров формы (vocab_size, D) типа float32.
        """

        # отбрасываем пустые наборы дескрипторов и проверяем, что данные вообще есть
        non_empty = [d for d in descriptor_list if d is not None and len(d) > 0]
        if not non_empty:
            raise ValueError("Не найденно дескрипторов.")

        # равномерно ограничиваем число точек с одного изображения, чтобы уложиться в max_descriptors
        number_point_per_image = max(1, self.max_descriptors // len(non_empty))
        generator = np.random.default_rng(seed=self.random_state)
        parts = []
        for d in non_empty:
            if len(d) > number_point_per_image:
                idx = generator.choice(len(d), number_point_per_image, replace=False)
                d = d[idx]
            parts.append(d)

        all_descriptors = np.vstack(parts).astype(np.float32, copy=False)

        # при избытке точек делаем дополнительный случайный отбор до верхнего лимита
        if len(all_descriptors) > self.max_descriptors:
            idx = generator.choice(len(all_descriptors), self.max_descriptors, replace=False)
            all_descriptors = all_descriptors[idx]

        # число точек для кластеризации должно быть не меньше числа кластеров
        if len(all_descriptors) < self.vocab_size:
            raise ValueError(
                f"Дескрипторов ({len(all_descriptors)}) меньше K ({self.vocab_size})"
            )

        self._descriptors_size = all_descriptors.shape[1]
        logger.info(
            "Обучение словаря: %d дескрипторов, D=%d, K=%d",
            len(all_descriptors),
            self._descriptors_size,
            self.vocab_size,
        )

        # выполняем кластеризацию minibatchkmeans с инициализацией k-means++ и выбираем лучший запуск по инерции
        self.kmeans = MiniBatchKMeans(
            init="k-means++",
            n_clusters=self.vocab_size,
            batch_size=1024,
            n_init=3,
            max_iter=100,
            max_no_improvement=10,
            random_state=self.random_state,
        )
        start_time = time.perf_counter()
        self.kmeans.fit(all_descriptors)
        t_mini_batch = time.perf_counter() - start_time
        self._cluster_centers = self.kmeans.cluster_centers_.astype(
            np.float32, copy=False
        )

        logger.info(
            "Словарь обучен за %.1f с: %s",
            t_mini_batch,
            self._cluster_centers.shape,
        )
        return self._cluster_centers

    def calculate_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """строит l1-нормированную bow-гистограмму визуальных слов для одного изображения.

        Args:
            descriptors (np.ndarray): матрица дескрипторов изображения формы (N, D).

        Raises:
            RuntimeError: если словарь визуальных слов еще не построен.

        Returns:
            np.ndarray: вектор долей визуальных слов длины vocab_size типа float32.
        """

        # без обученного кластеризатора сопоставить дескрипторы визуальным словам нельзя
        if self.kmeans is None:
            raise RuntimeError("Словарь еще не построен.")

        # для изображения без дескрипторов возвращаем нулевую гистограмму
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)

        # назначаем каждому дескриптору номер ближайшего кластера (визуального слова)
        words = self.kmeans.predict(descriptors.astype(np.float32))

        # подсчитываем частоту каждого визуального слова в рамках изображения
        counts = np.bincount(words, minlength=self.vocab_size)

        # выполняем l1-нормализацию, чтобы гистограмма не зависела от числа дескрипторов
        total = counts.sum()
        if total == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)
        return (counts / total).astype(np.float32)


    def calculate_histograms(self, descriptor_list: list[np.ndarray]) -> np.ndarray:
        """строит матрицу bow-гистограмм для списка изображений.

        Args:
            descriptor_list (list[np.ndarray]): список матриц дескрипторов (N_i, D) для каждого изображения,
                где N_i - число дескрипторов на i-м изображении, D - размерность одного дескриптора.

        Returns:
            np.ndarray: матрица гистограмм формы (M, vocab_size) типа float32.
        """

        # собираем гистограмму для каждого изображения в единую матрицу (M, K)
        return np.vstack([self.calculate_histogram(d) for d in descriptor_list])

    def train(self, histograms: np.ndarray, labels: list[str] | np.ndarray) -> None:
        """кодирует метки классов и обучает классификатор на матрице bow-гистограмм.

        Args:
            histograms (np.ndarray): матрица гистограмм обучающей выборки формы (M, vocab_size).
            labels (list[str] | np.ndarray): массив или список меток классов длины M.

        Raises:
            ValueError: если histograms не двумерная, число столбцов не равно vocab_size, выборка пуста или длины не совпадают.
        """

        # проверяем корректность формы матрицы признаков и согласованность с разметкой
        if histograms.ndim != 2 or histograms.shape[1] != self.vocab_size:
            raise ValueError(
                f"Ожидалось гистограммы (M,{self.vocab_size}), получено: {histograms.shape}"
            )
        if len(histograms) == 0:
            raise ValueError("Число гистограмм = 0!")
        if len(histograms) != len(labels):
            raise ValueError(
                f"Число гистограмм не совпадает с числом меток: {len(histograms)} != {len(labels)}"
            )

        # переводим строковые или числовые метки в целочисленные индексы классов
        self._label_encoder = LabelEncoder()
        encoder_labels = self._label_encoder.fit_transform(labels)
        self._class_names = list(self._label_encoder.classes_)

        # создаем экземпляр выбранного классификатора и обучаем его на гистограммах
        self.classifier = CLASSIFIERS[self.classifier_name](self.random_state)

        logger.info(
            "Обучаем классификатор %r, %d гистограмм, %d классов.",
            self.classifier_name,
            len(histograms),
            len(self._class_names),
        )
        self.classifier.fit(
            histograms.astype(np.float32, copy=False), encoder_labels
        )
        logger.info("Классификатор обучен. Классы: %s", self._class_names)

    def predict(self, histograms: np.ndarray) -> list[str] | str:
        """предсказывает имя класса для одной bow-гистограммы или батча гистограмм.

        Args:
            histograms (np.ndarray): гистограмма одного изображения формы (K,) или матрица
                гистограмм (M, K), где K - размер словаря визуальных слов, а M - число изображений.

        Raises:
            RuntimeError: если классификатор еще не обучен.
            ValueError: если размерность или число столбцов histograms не соответствует (M, K).

        Returns:
            list[str] | str: строка с именем класса для входа (K,) или список строк длины M для (M, K).
        """

        # без обученного классификатора предсказание невозможно
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен, нужно вызвать train перед predict!")

        # приводим одномерный вход (K,) к батчу (1, K), чтобы унифицировать обработку
        single = histograms.ndim == 1
        if single:
            histograms = histograms[None, :]

        # проверяем, что после приведения форм матрица имеет вид (M, K)
        if histograms.ndim != 2 or histograms.shape[1] != self.vocab_size:
            raise ValueError(
                f"Ожидались гистограммы (M, {self.vocab_size}), "
                f"получено {histograms.shape}"
            )

        # получаем числовые метки классов и переводим их обратно в исходные имена
        encoded = self.classifier.predict(histograms.astype(np.float32, copy=False))
        names = self._label_encoder.inverse_transform(encoded).tolist()

        return names[0] if single else names

    def save_model(self, path_to_save: str | None) -> None:
        """сохраняет словарь визуальных слов, классификатор и конфигурацию модели в файл.

        Args:
            path_to_save (str | None): путь к файлу для сохранения (например, "model.joblib").

        Raises:
            ValueError: если путь для сохранения не задан или пуст.
            RuntimeError: если словарь визуальных слов не построен или классификатор не обучен.
        """

        if not path_to_save:
            raise ValueError("Не указан путь для сохранения модели.")

        # сохраняем модель только после построения словаря и обучения классификатора
        if self.kmeans is None:
            raise RuntimeError("Словарь не построен: нечего сохранять")
        if self.classifier is None:
            raise RuntimeError(
                "Классификатор не обучен: вызовите train перед save_model"
            )

        # упаковываем параметры, кластеризатор и кодировщик классов в единый словарь состояния
        state = {
            "format_version": 1,
            "extractor_name": self.extractor_name,
            "vocab_size": self.vocab_size,
            "max_descriptors": self.max_descriptors,
            "classifier_name": self.classifier_name,
            "random_state": self.random_state,
            "descriptors_size": self._descriptors_size,
            "cluster_centers": self._cluster_centers,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
            "label_encoder": self._label_encoder,
            "class_names": self._class_names,
        }

        # сжимаем данные при сериализации (уровень 3 — баланс скорости и размера файла)
        joblib.dump(state, path_to_save, compress=3)
        logger.info("Модель сохранена: %s", path_to_save)

        
    @classmethod
    def load_model(cls, path_to_load: str) -> "BoW":
        """загружает сохраненную модель bow и возвращает готовый экземпляр класса.

        Args:
            path_to_load (str): путь к файлу модели, созданному методом save_model.

        Raises:
            ValueError: если путь пуст или версия формата файла не поддерживается.

        Returns:
            BoW: экземпляр BoW с восстановленным словарем и обученным классификатором.
        """

        if not path_to_load:
            raise ValueError("Не указан путь для загрузки модели.")

        # читаем сериализованный словарь состояния с диска
        state = joblib.load(path_to_load)

        # проверяем совместимость формата перед восстановлением полей
        if state.get("format_version") != 1:
            raise ValueError(
                f"Неподдерживаемая версия формата: {state.get('format_version')}"
            )

        # создаем новый объект класса с сохраненными гиперпараметрами
        model = cls(
            extractor=state["extractor_name"],
            vocab_size=state["vocab_size"],
            max_descriptors=state["max_descriptors"],
            classifier=state["classifier_name"],
            random_state=state["random_state"],
        )

        # восстанавливаем обученные компоненты и метаданные классов
        model._descriptors_size = state["descriptors_size"]
        model._cluster_centers = state["cluster_centers"]
        model.kmeans = state["kmeans"]
        model.classifier = state["classifier"]
        model._label_encoder = state["label_encoder"]
        model._class_names = state["class_names"]

        logger.info(
            "Модель загружена: %s (экстрактор %s, K=%d, классов %d)",
            path_to_load,
            model.extractor_name,
            model.vocab_size,
            len(model._class_names) if model._class_names else 0,
        )
        return model

