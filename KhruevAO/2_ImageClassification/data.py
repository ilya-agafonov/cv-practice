"""Load the official architecture dataset and keep train/test disjoint."""

from abc import ABC, abstractmethod
from collections import defaultdict
from filecmp import cmp
from pathlib import Path
import logging

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SOURCES = {"nnsudataset", "extdataset"}


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class DataLoader(ABC):
    @abstractmethod
    def load(self, split, limit=0):
        """Return (image path, class) pairs for the requested split."""


class ArchitectureDataLoader(DataLoader):
    def __init__(self, root):
        root = Path(root)
        candidates = [root, *(p.parent for p in root.rglob("trainval") if p.is_dir())]
        self.root = next((p for p in candidates
                          if (p / "trainval").is_dir() and (p / "test").is_dir()), None)
        if self.root is None:
            raise ValueError(f"Expected trainval/ and test/ inside {root}")

    def scan(self, split):
        folder = self.root / split
        records = []
        for group in sorted(p for p in folder.iterdir() if p.is_dir()):
            classes = sorted(p for p in group.iterdir() if p.is_dir()) if group.name.lower() in SOURCES else [group]
            for class_dir in classes:
                records.extend((path, class_dir.name) for path in sorted(class_dir.rglob("*"))
                               if path.is_file() and path.suffix.lower() in EXTENSIONS)
        if not records:
            raise ValueError(f"No images in {folder}")
        return records

    def load(self, split, limit=0):
        records = self.scan(split)
        classes = {label for _, label in records}
        if split == "trainval":
            test_by_size = defaultdict(list)
            for path, _ in self.scan("test"):
                test_by_size[path.stat().st_size].append(path)
            filtered = [(path, label) for path, label in records
                        if not any(cmp(path, candidate, shallow=False)
                                   for candidate in test_by_size[path.stat().st_size])]
            logging.info("Exact test duplicates excluded from trainval: %d", len(records) - len(filtered))
            records = filtered
            if {label for _, label in records} != classes:
                raise ValueError("A training class became empty after removing test duplicates.")
        if limit:
            by_class = defaultdict(list)
            for path, label in records:
                by_class[label].append((path, label))
            records = [record for group in by_class.values() for record in group[:limit]]
        logging.info("%s: %d images, %d classes", split, len(records), len(classes))
        return records
