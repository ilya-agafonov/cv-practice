from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np


def plot_histogram(
    hist: np.ndarray,
    save_path: str | Path | None = None,
    title: str = "BoW histogram",
    show: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(hist)), hist)
    ax.set_xlabel("Номер визуального слова")
    ax.set_ylabel("Доля дескрипторов")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def visualize_image_with_histogram(
    image: np.ndarray,
    hist: np.ndarray,
    predicted_class: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title(predicted_class)
    axes[0].axis("off")

    axes[1].bar(range(len(hist)), hist)
    axes[1].set_xlabel("Номер визуального слова")
    axes[1].set_ylabel("Доля дескрипторов")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)