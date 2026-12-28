"""визуализация bow-гистограмм, изображений и сохранение результатов."""

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _finish_figure(figure, save_path, show) -> None:
    """сохраняет график, при необходимости показывает его и закрывает фигуру.

    Args:
        figure (_type_): объект фигуры matplotlib.
        save_path (str | None): путь для сохранения изображения или none.
        show (bool): флаг отображения графика в окне.

    Returns:
        None: ничего не возвращает, освобождает ресурсы фигуры.
    """

    # сохраняем фигуру на диск до закрытия, если задан путь
    if save_path is not None:
        figure.savefig(save_path)
    if show:
        plt.show()
    plt.close(figure)


def plot_histogram(
    histogram,
    title: str = "BoW-гистограмма",
    save_path=None,
    show: bool = False,
) -> None:
    """строит и сохраняет столбчатую гистограмму визуальных слов.

    Args:
        histogram (_type_): одномерный массив частот или весов визуальных слов.
        title (str): заголовок графика.
        save_path (str | None): путь для сохранения графика или none.
        show (bool): флаг отображения окна matplotlib.

    Returns:
        None: ничего не возвращает.
    """

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(np.arange(len(histogram)), histogram, width=1.0, color="steelblue")
    axis.set_xlabel("Номер визуального слова")
    axis.set_ylabel("Частота")
    axis.set_title(title)
    axis.set_xlim(-0.5, len(histogram) - 0.5)
    _finish_figure(figure, save_path, show)


def visualize_image_with_histogram(
    image,
    histogram,
    predicted_class=None,
    keypoints=None,
    save_path=None,
    show: bool = False,
) -> None:
    """рисует исходное изображение с ключевыми точками и гистограмму визуальных слов рядом.

    Args:
        image (_type_): входное изображение в формате bgr.
        histogram (_type_): массив значений гистограммы визуальных слов.
        predicted_class (_type_, optional): предсказанное имя класса для заголовка.
        keypoints (_type_, optional): список ключевых точек opencv для отрисовки.
        save_path (str | None): путь для сохранения итоговой картинки или none.
        show (bool): флаг отображения окна matplotlib.

    Returns:
        None: ничего не возвращает.
    """

    # переводим из bgr в rgb для корректного отображения в matplotlib
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if keypoints is not None:
        rgb = cv2.drawKeypoints(rgb, keypoints, None, color=(0, 255, 0))

    figure, (image_axis, histogram_axis) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    # левая панель: изображение и предсказанный класс
    image_axis.imshow(rgb)
    image_axis.set_title(
        f"Предсказанный класс: {predicted_class}"
        if predicted_class
        else "Изображение"
    )
    image_axis.axis("off")

    # правая панель: распределение визуальных слов
    histogram_axis.bar(
        np.arange(len(histogram)), histogram, width=1.0, color="steelblue"
    )
    histogram_axis.set_xlabel("Номер визуального слова")
    histogram_axis.set_ylabel("Частота")
    histogram_axis.set_title("BoW-гистограмма")
    histogram_axis.set_xlim(-0.5, len(histogram) - 0.5)

    _finish_figure(figure, save_path, show)