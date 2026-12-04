"""Вспомогательные функции: логирование, seed, работа с путями."""

import logging
import random
import sys
import time
from pathlib import Path

import numpy as np


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Настраивает логирование в консоль и, опционально, в файл."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        ensure_dir(Path(log_file).parent)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def ensure_dir(path: str | Path) -> Path:
    """Создаёт директорию. Если передан путь к файлу, создаёт его родителя."""
    path = Path(path)
    if path.suffix:
        path = path.parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    """Фиксирует seed для random, numpy и torch (если он установлен)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def format_duration(seconds: float) -> str:
    """Форматирует длительность в удобочитаемый вид."""
    seconds = int(round(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} ч {minutes} мин {sec} с"
    if minutes:
        return f"{minutes} мин {sec} с"
    return f"{sec} с"


class Timer:
    """Простой контекстный менеджер для замера времени."""

    def __init__(self) -> None:
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed = time.perf_counter() - self.start
