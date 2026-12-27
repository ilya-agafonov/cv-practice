from pathlib import Path

import cv2
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_figure(figure: Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)


def plot_histogram(
    histogram: np.ndarray, axes: Axes | None = None, *, output: Path | None = None
) -> Axes:
    if axes is None:
        figure = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
    axes.bar(np.arange(histogram.size), histogram, width=1, color="#245a81")
    axes.set(xlabel="Visual word index", ylabel="Relative frequency", ylim=(0, None))
    if output is not None:
        save_figure(axes.get_figure(), output)
    return axes


def visualize_image_with_histogram(
    image: np.ndarray, histogram: np.ndarray, label: str, output: Path
) -> None:
    figure = Figure(figsize=(11, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    figure.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    figure.suptitle(f"Predicted class {label}", fontsize=13)
    image_axes, hist_axes = figure.subplots(1, 2)
    image_axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    image_axes.set_axis_off()
    plot_histogram(histogram, hist_axes)
    save_figure(figure, output)
