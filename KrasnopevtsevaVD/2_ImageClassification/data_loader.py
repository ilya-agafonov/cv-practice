from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from utils import list_image_files


@dataclass
class Sample:
    path: Path
    label: int
    class_name: str
    source: str          


class DataLoader(ABC):

    @abstractmethod
    def class_names(self) -> list[str]:
        #индекс = метка
        ...

    @abstractmethod
    def get_samples(self, split: str) -> list[Sample]:
        ...

    @abstractmethod
    def num_classes(self) -> int:
        ...


class LandmarksDataLoader(DataLoader):

    DEFAULT_SOURCES = ("NNSUDataset", "ExtDataset")

    def __init__(
        self,
        data_root: str | Path,
        sources: tuple[str, ...] | list[str] | None = None,
    ):
        self.data_root = Path(data_root)
        self._train_dir = self.data_root / "trainval"
        self._test_dir = self.data_root / "test"

        if not self._train_dir.exists():
            raise FileNotFoundError(f"Нет папки trainval: {self._train_dir}")
        if not self._test_dir.exists():
            raise FileNotFoundError(f"Нет папки test: {self._test_dir}")

        self._sources = tuple(sources) if sources else self.DEFAULT_SOURCES
        for src in self._sources:
            if not (self._train_dir / src).is_dir():
                raise FileNotFoundError(
                    f"В trainval нет источника {src!r}: {self._train_dir / src}"
                )
            if not (self._test_dir / src).is_dir():
                raise FileNotFoundError(
                    f"В test нет источника {src!r}: {self._test_dir / src}"
                )

        # Собираем классы как объединение по всем источникам (trainval)
        class_set: set[str] = set()
        for src in self._sources:
            src_dir = self._train_dir / src
            class_set.update(p.name for p in src_dir.iterdir() if p.is_dir())

        if not class_set:
            raise ValueError(f"В {self._train_dir} не найдено классов")

        self._class_names = sorted(class_set)
        self._class_to_idx = {name: i for i, name in enumerate(self._class_names)}

        # Проверяем, что в test присутствуют те же классы (хотя бы в одном источнике)
        test_class_set: set[str] = set()
        for src in self._sources:
            src_dir = self._test_dir / src
            test_class_set.update(p.name for p in src_dir.iterdir() if p.is_dir())
        missing_in_test = class_set - test_class_set
        if missing_in_test:
            raise ValueError(f"В test отсутствуют классы: {sorted(missing_in_test)}")

    def class_names(self) -> list[str]:
        return list(self._class_names)

    def num_classes(self) -> int:
        return len(self._class_names)

    def _collect(self, split_dir: Path) -> list[Sample]:
        samples: list[Sample] = []
        for src in self._sources:
            src_dir = split_dir / src
            for class_name in self._class_names:
                class_dir = src_dir / class_name
                if not class_dir.is_dir():
                    continue
                # Рекурсивный обход: на случай вложенных подпапок внутри класса
                for img_path in list_image_files(class_dir):
                    samples.append(Sample(
                        path=img_path,
                        label=self._class_to_idx[class_name],
                        class_name=class_name,
                        source=src,
                    ))
        return samples

    def get_samples(self, split: str) -> list[Sample]:
        if split == "train":
            return self._collect(self._train_dir)
        if split == "test":
            return self._collect(self._test_dir)
        raise ValueError(f"Неизвестный split: {split!r} (ожидается 'train' или 'test')")