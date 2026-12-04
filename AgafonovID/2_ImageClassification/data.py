"""Загрузка изображений и датасета архитектурных достопримечательностей."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def read_image(path: str | Path) -> np.ndarray:
    """Читает BGR-изображение.

    Используется imdecode вместо imread, чтобы корректно работать с
    кириллическими путями в Windows.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {path}")

    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


class DataLoader(ABC):
    """Интерфейс загрузчика данных."""

    @abstractmethod
    def load(
        self,
        split: str,
        class_names: list[str] | None = None,
    ) -> tuple[list[Path], np.ndarray, list[str]]:
        """Возвращает пути, числовые метки и список классов."""


class LandmarksDataLoader(DataLoader):
    """Загрузчик набора данных с архитектурными достопримечательностями.

    Ожидаемая структура:
        Dataset/
            trainval/
                ExtDataset/<class>/*.jpg
                NNSUDataset/<class>/*.jpg
            test/
                ExtDataset/<class>/*.jpg
                NNSUDataset/<class>/*.jpg
    """

    SOURCES = {
        "ext": ("ExtDataset",),
        "nnsu": ("NNSUDataset",),
        "both": ("ExtDataset", "NNSUDataset"),
    }

    def __init__(
        self,
        root: str | Path,
        dataset: str = "both",
        max_per_class: int | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Директория набора данных не найдена: {self.root}")
        if dataset not in self.SOURCES:
            raise ValueError(
                f"Неизвестный источник данных: {dataset}. "
                f"Доступны: {', '.join(self.SOURCES)}"
            )
        if max_per_class is not None and max_per_class <= 0:
            raise ValueError("max_per_class должен быть положительным")
        if limit is not None and limit <= 0:
            raise ValueError("limit должен быть положительным")

        self.dataset = dataset
        self.sources = self.SOURCES[dataset]
        self.max_per_class = max_per_class
        self.limit = limit
        self.seed = seed

    def _collect_split(self, split: str) -> dict[str, list[Path]]:
        """Собирает файлы split'а, объединяя выбранные источники."""
        # В наборе обучающая выборка называется trainval, а тестовая — test.
        split_dir = self.root / ("trainval" if split == "train" else split)
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Не найдена выборка: {split_dir}")

        class_to_paths: dict[str, list[Path]] = {}
        for source in self.sources:
            source_dir = split_dir / source
            if not source_dir.is_dir():
                logger.warning("Источник отсутствует и будет пропущен: %s", source_dir)
                continue

            for class_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
                files = sorted(
                    p
                    for p in class_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                if not files:
                    logger.warning("Пустая директория класса: %s", class_dir)
                    continue
                class_to_paths.setdefault(class_dir.name, []).extend(files)

        if not class_to_paths:
            raise RuntimeError(
                f"В выборке {split_dir} не найдено изображений. "
                "Проверьте путь к набору данных и выбранный источник."
            )
        return class_to_paths

    def load(
        self,
        split: str,
        class_names: list[str] | None = None,
    ) -> tuple[list[Path], np.ndarray, list[str]]:
        """Загружает выборку.

        Args:
            split: ``train`` или ``test``.
            class_names: если задан, используется этот порядок классов
                (например, из сохранённой модели). Классы, которых нет
                в текущей выборке, просто получат ноль изображений.
        """
        if split not in {"train", "test"}:
            raise ValueError("split должен быть 'train' или 'test'")

        class_to_paths = self._collect_split(split)
        if class_names is None:
            class_names = sorted(class_to_paths)
        else:
            class_names = list(class_names)
            unknown = sorted(set(class_to_paths) - set(class_names))
            if unknown:
                logger.warning(
                    "В выборке %s есть классы, отсутствующие в модели, "
                    "они будут пропущены: %s",
                    split,
                    ", ".join(unknown),
                )

        rng = np.random.default_rng(self.seed + (0 if split == "train" else 10_000))
        paths: list[Path] = []
        labels: list[int] = []

        for class_index, class_name in enumerate(class_names):
            items = class_to_paths.get(class_name, [])
            if not items:
                logger.warning(
                    "Класс %s отсутствует в выборке %s", class_name, split
                )
                continue
            if self.max_per_class is not None and len(items) > self.max_per_class:
                chosen = rng.choice(len(items), self.max_per_class, replace=False)
                items = [items[i] for i in sorted(chosen)]
            paths.extend(items)
            labels.extend([class_index] * len(items))

        if not paths:
            raise RuntimeError(
                f"После фильтрации в выборке {split} не осталось изображений"
            )

        if self.limit is not None and len(paths) > self.limit:
            chosen = rng.choice(len(paths), self.limit, replace=False)
            chosen = np.sort(chosen)
            paths = [paths[i] for i in chosen]
            labels = [labels[i] for i in chosen]

        labels_array = np.asarray(labels, dtype=np.int64)
        logger.info(
            "Выборка %s: %d изображений, %d классов (источник: %s)",
            split,
            len(paths),
            len(class_names),
            self.dataset,
        )
        return paths, labels_array, class_names
