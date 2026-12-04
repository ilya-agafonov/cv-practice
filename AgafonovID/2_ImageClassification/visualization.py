"""Визуализация BoW-гистограмм, предсказаний и матрицы ошибок."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils import ensure_dir


def _top_words(histogram: np.ndarray, top_k: int | None) -> tuple[np.ndarray, np.ndarray]:
    histogram = np.asarray(histogram, dtype=np.float32)
    if top_k is not None and 0 < top_k < histogram.size:
        indices = np.argsort(histogram)[::-1][:top_k]
        return indices, histogram[indices]
    indices = np.arange(histogram.size)
    return indices, histogram


def _draw_histogram(
    axis,
    histogram: np.ndarray,
    top_k: int | None = 30,
    title: str = "BoW histogram",
) -> None:
    indices, values = _top_words(histogram, top_k)
    axis.bar(np.arange(values.size), values, color="#3b82f6")
    axis.set_title(title)
    axis.set_xlabel("Visual word index")
    axis.set_ylabel("Normalized frequency")
    axis.grid(axis="y", alpha=0.3)
    axis.set_xticks(np.arange(values.size))
    axis.set_xticklabels(indices, rotation=90, fontsize=7)


def plot_histogram(
    histogram: np.ndarray,
    save_path: str | Path | None = None,
    title: str = "BoW histogram",
    top_k: int | None = 30,
):
    """Рисует BoW-гистограмму и при необходимости сохраняет её."""
    figure, axis = plt.subplots(figsize=(12, 4))
    _draw_histogram(axis, histogram, top_k=top_k, title=title)
    figure.tight_layout()

    if save_path is not None:
        ensure_dir(Path(save_path).parent)
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return figure


def visualize_image_with_histogram(
    image: np.ndarray,
    histogram: np.ndarray,
    predicted_class: str | None = None,
    true_class: str | None = None,
    save_path: str | Path | None = None,
    top_k: int | None = 30,
):
    """Показывает изображение рядом с его BoW-гистограммой."""
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(16, 5),
        gridspec_kw={"width_ratios": [1.0, 1.5]},
    )

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].axis("off")
    title_parts = []
    if predicted_class:
        title_parts.append(f"Predicted: {predicted_class}")
    if true_class:
        title_parts.append(f"True: {true_class}")
    axes[0].set_title("\n".join(title_parts) if title_parts else "Input image")

    _draw_histogram(axes[1], histogram, top_k=top_k)
    figure.tight_layout()

    if save_path is not None:
        ensure_dir(Path(save_path).parent)
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return figure


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: list[str],
    save_path: str | Path | None = None,
    normalize: bool = True,
):
    """Рисует матрицу ошибок."""
    matrix = np.asarray(confusion_matrix, dtype=np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums != 0,
        )

    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_title("Confusion matrix" + (" (normalized)" if normalize else ""))
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=90, fontsize=6)
    axis.set_yticklabels(class_names, fontsize=6)
    figure.tight_layout()

    if save_path is not None:
        ensure_dir(Path(save_path).parent)
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return figure
