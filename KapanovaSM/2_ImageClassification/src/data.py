"""Загрузчики данных для набора архитектурных достопримечательностей.

Поддерживаемая структура (как в README преподавателя):

    Dataset/
    ├── trainval/
    │   ├── NNSUDataset/<класс>/<изображения>
    │   └── ExtDataset/<класс>/<изображения>
    └── test/
        ├── NNSUDataset/<класс>/<изображения>
        └── ExtDataset/<класс>/<изображения>

Также поддерживается плоская структура trainval/<класс>/<изображения>.
Классы определяются как имена каталогов, непосредственно содержащих
изображения (прямо или в подпапках), на глубине 1 или 2 от split-каталога.

Ключевое отличие от предыдущей версии: метод load_paths() возвращает
ТОЛЬКО пути и метки, не загружая изображения в память. Это позволяет
обрабатывать датасет потоково (по одному изображению) и не упираться
в OutOfMemory на полной выборке.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def read_image(path) -> np.ndarray | None:
    """Чтение изображения по пути с не-ASCII символами (Windows).

    Возвращает RGB-изображение (uint8) или None при ошибке.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


class DataLoader(ABC):
    """Абстрактный загрузчик размеченных данных."""

    limit_per_class: int | None = None

    @abstractmethod
    def find_classes(self, root: Path) -> Tuple[List[str], Dict[str, int]]:
        """Найти классы в корне датасета.

        Возвращает список имен классов и маппинг имя -> индекс.
        """

    @abstractmethod
    def list_samples(self, class_name: str) -> List[Path]:
        """Вернуть список путей к изображениям данного класса."""

    # ---------- потоковый режим (основной) ----------

    def load_paths(self, root_dir: str) -> Tuple[List[Path], List[str]]:
        """Возвращает пути и строковые метки, НЕ загружая изображения.

        Это предпочтительный способ: память не растёт с размером датасета.
        """
        root = Path(root_dir)
        class_names, _ = self.find_classes(root)

        paths: List[Path] = []
        labels: List[str] = []

        for class_name in class_names:
            samples = self.list_samples(class_name)
            count = 0
            for p in samples:
                if self.limit_per_class is not None and count >= self.limit_per_class:
                    break
                paths.append(p)
                labels.append(class_name)
                count += 1

        logger.info(
            "Найдено %d изображений в %d классах (пути, без загрузки)",
            len(paths), len(class_names),
        )
        if not paths:
            raise RuntimeError(
                f"Не найдено ни одного изображения в {root_dir}. "
                f"Проверьте структуру каталогов."
            )
        return paths, labels

    # ---------- старый режим (в память) ----------

    def load(self, root_dir: str) -> Tuple[List[np.ndarray], List[str]]:
        """Загрузить все изображения в память и вернуть (images, labels).

        Используйте только для маленьких выборок / отладки. На полной
        выборке легко получить OutOfMemory — применяйте load_paths().
        """
        paths, labels = self.load_paths(root_dir)
        images: List[np.ndarray] = []
        kept_labels: List[str] = []
        skipped = 0
        for p, lbl in zip(paths, labels):
            img = self._imread_unicode(p)
            if img is None:
                skipped += 1
                continue
            # возвращаем RGB, как read_image
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            kept_labels.append(lbl)
        logger.info(
            "Загружено %d изображений из %d классов (пропущено %d битых)",
            len(images), len(set(kept_labels)), skipped,
        )
        if not images:
            raise RuntimeError(f"Не удалось загрузить ни одного изображения из {root_dir}")
        return images, kept_labels

    @staticmethod
    def _imread_unicode(path: Path):
        """Чтение изображения с кириллицей в пути через np.fromfile (BGR)."""
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None


class ArchitectureDataLoader(DataLoader):
    """Загрузчик набора архитектурных достопримечательностей."""

    def __init__(self, split: str = "trainval", limit_per_class: int | None = None):
        """
        :param split: 'trainval' или 'test'
        :param limit_per_class: лимит изображений на один класс (для отладки)
        """
        self.split = split
        self.limit_per_class = limit_per_class
        self.root: Path | None = None
        self._class_dirs: Dict[str, List[Path]] = {}

    def find_classes(self, root: Path) -> Tuple[List[str], Dict[str, int]]:
        split_dir = root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Директория выборки не найдена: {split_dir}")

        self.root = root
        class_dirs: Dict[str, List[Path]] = {}

        def add_class_dir(name: str, d: Path) -> None:
            class_dirs.setdefault(name, []).append(d)

        for first in sorted(split_dir.iterdir()):
            if not first.is_dir():
                continue
            has_images_direct = any(first.glob(ext) for ext in IMAGE_EXTS)
            sub_with_imgs = [
                sub for sub in first.iterdir()
                if sub.is_dir() and any(next(sub.rglob(ext), None) for ext in IMAGE_EXTS)
            ]

            if first.name in ("ExtDataset", "NNSUDataset") and sub_with_imgs:
                # trainval/<источник>/<класс>/
                for sub in sorted(sub_with_imgs):
                    add_class_dir(sub.name, sub)
            elif sub_with_imgs and not has_images_direct:
                # generic trainval/<источник>/<класс>/
                for sub in sorted(sub_with_imgs):
                    add_class_dir(sub.name, sub)
            elif has_images_direct:
                # плоская trainval/<класс>/
                add_class_dir(first.name, first)

        self._class_dirs = class_dirs
        classes = sorted(class_dirs)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        logger.info(
            "Найдено %d классов в %s (%s)",
            len(classes), split_dir, ", ".join(classes[:5]) + ("..." if len(classes) > 5 else ""),
        )
        return classes, class_to_idx

    def list_samples(self, class_name: str) -> List[Path]:
        dirs = self._class_dirs.get(class_name, [])
        files: List[Path] = []
        for d in dirs:
            for ext in IMAGE_EXTS:
                files.extend(d.rglob(ext))
        return sorted(files)