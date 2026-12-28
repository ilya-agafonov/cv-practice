"""Интерфейс для загрузки данных (картинок) для дальнейшей их обработки."""

from abc import ABC, abstractmethod
import os

from utils import list_image_files

class DataLoader(ABC):
    """абстрактный интерфейс загрузчика датасета с путями к изображениям и метками."""

    @property
    @abstractmethod
    def class_names(self) -> list[str]:
        """возвращает список имен классов в фиксированном порядке индексов.

        Returns:
            list[str]: упорядоченный список названий классов.
        """

        pass

    @abstractmethod
    def load(self, split: str) -> tuple[list[str], list[int]]:
        """загружает пути к изображениям и соответствующие числовые метки для разбиения.

        Args:
            split (str): название разбиения выборки (например, trainval или test).

        Returns:
            tuple[list[str], list[int]]: кортеж (paths, labels), где paths - пути к файлам,
                а labels - целочисленные метки классов.
        """

        pass


class LandmarksDataLoader(DataLoader):
    """загрузчик датасета архитектурных объектов со структурой root/split/source/class_name."""

    test_or_trainval = ("test", "trainval")
    ext_or_nnsu = ("ExtDataset", "NNSUDataset")

    def __init__(self, root: str, sources: tuple[str, ...] = ext_or_nnsu) -> None:
        """проверяет корневой каталог и источники данных, затем собирает список классов.

        Args:
            root (str): корневой путь к датасету с папками разбиений test и trainval.
            sources (tuple[str, ...]): кортеж используемых источников данных (по умолчанию все доступные).

        Raises:
            FileNotFoundError: если корневая директория root не существует.
            ValueError: если в sources передано недопустимое имя источника или не найдено классов.
        """

        if not os.path.isdir(root):
            raise FileNotFoundError(f"Директория не найдена: {root}")

        # проверяем каждое имя источника до сохранения конфигурации
        for source in sources:
            if source not in self.ext_or_nnsu:
                raise ValueError(
                    f"Неправильный источник: {source}. "
                    f"Допустимые: {', '.join(self.ext_or_nnsu)}"
                )

        self.root = root
        self.sources = list(sources)
        self._class_names = self._collect_class_names()

    def _collect_class_names(self) -> list[str]:
        """собирает единый отсортированный список имен классов по всем разбиениям и источникам.

        Raises:
            ValueError: если ни в одной директории источников не найдено папок классов.

        Returns:
            list[str]: отсортированный список уникальных названий классов.
        """

        names = set()
        # собираем классы по всем разбиениям и источникам, чтобы индексы меток были едиными
        for split in self.test_or_trainval:
            for source in self.ext_or_nnsu:
                source_dir = os.path.join(self.root, split, source)
                if not os.path.isdir(source_dir):
                    continue
                for name in os.listdir(source_dir):
                    if os.path.isdir(os.path.join(source_dir, name)):
                        names.add(name)

        if not names:
            raise ValueError(f"В {self.root} не найдено ни одного класса")
        return sorted(names)

    @property
    def class_names(self) -> list[str]:
        """возвращает отсортированный список имен классов датасета.

        Returns:
            list[str]: список названий классов.
        """

        return self._class_names

    def load(self, split: str) -> tuple[list[str], list[int]]:
        """загружает пути к изображениям и числовые метки классов для указанного split.

        Args:
            split (str): название разбиения выборки (например, trainval или test).

        Raises:
            ValueError: если передан неизвестный split или в разбиении не найдено изображений.
            FileNotFoundError: если отсутствует директория выбранного источника для данного split.

        Returns:
            tuple[list[str], list[int]]: кортеж (paths, labels) со списками путей и меток классов.
        """

        if split not in self.test_or_trainval:
            raise ValueError(
                f"Неизвестный split: {split}. "
                f"Доступны: {', '.join(self.test_or_trainval)}"
            )

        paths, labels = [], []
        # обходим только выбранные источники для запрошенного разбиения
        for source in self.sources:
            source_dir = os.path.join(self.root, split, source)
            if not os.path.isdir(source_dir):
                raise FileNotFoundError(f"Директория не найдена: {source_dir}")

            # номер метки соответствует позиции класса в фиксированном списке self._class_names
            for number_label, class_name in enumerate(self.class_names):
                class_dir = os.path.join(source_dir, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for path in list_image_files(class_dir):
                    paths.append(path)
                    labels.append(number_label)

        if not paths:
            raise ValueError(f"В '{split}' не найдено ни одной картинки")
        return paths, labels
                





