"""Визуализация BoW-гистограмм и изображения с предсказанием.

Функции:
    plot_histogram(hist, save_path=None, title=..., top_k=5)
    visualize_image_with_histogram(image, hist, save_path=None, title="")

Поведение:
    - если save_path задан — рисунок сохраняется в PNG (каталог создаётся),
      фигура закрывается;
    - если save_path=None — вызывается plt.show().
"""

import os

import matplotlib
matplotlib.use("Agg")  # безопасно для headless-режима; show() всё равно работает
import matplotlib.pyplot as plt
import numpy as np


def plot_histogram(hist: np.ndarray, save_path: str | None = None,
                   title: str = "BoW histogram", top_k: int = 5) -> None:
    """Столбчатая диаграмма BoW-гистограммы.

    :param hist: массив частот длины K (сумма ~1.0)
    :param save_path: путь для сохранения PNG; если None — plt.show()
    :param title: заголовок графика
    :param top_k: сколько самых частых слов подсветить и подписать (0 — не подписывать)
    """
    hist = np.asarray(hist, dtype=float).ravel()
    fig, ax = plt.subplots(figsize=(10, 3))
    bars = ax.bar(np.arange(len(hist)), hist, width=1.0, color="steelblue")

    if top_k and len(hist):
        top = np.argsort(hist)[-top_k:][::-1]
        for i in top:
            if hist[i] <= 0:
                continue
            bars[i].set_color("crimson")
            ax.annotate(
                f"w{i} ({hist[i]:.2%})",
                xy=(i, hist[i]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_title(title)
    ax.set_xlabel("visual word")
    ax.set_ylabel("frequency")

    if save_path:
        out_dir = os.path.dirname(os.path.abspath(save_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=120)
        plt.close(fig)
    else:
        plt.show()


def visualize_image_with_histogram(image: np.ndarray, hist: np.ndarray,
                                   save_path: str | None = None,
                                   title: str = "") -> None:
    """Изображение и его BoW-гистограмма на одном рисунке.

    :param image: RGB- или BGR-изображение (np.ndarray uint8); функция не меняет каналы
    :param hist: BoW-гистограмма длины K
    :param save_path: путь для сохранения PNG; если None — plt.show()
    :param title: подпись под изображением (например, предсказанный класс)
    """
    hist = np.asarray(hist, dtype=float).ravel()
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    axes[0].imshow(image)
    axes[0].set_title(title or "image")
    axes[0].axis("off")

    axes[1].bar(np.arange(len(hist)), hist, width=1.0, color="steelblue")
    axes[1].set_title("BoW histogram")
    axes[1].set_xlabel("visual word")
    axes[1].set_ylabel("frequency")

    fig.tight_layout()

    if save_path:
        out_dir = os.path.dirname(os.path.abspath(save_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=120)
        plt.close(fig)
    else:
        plt.show()