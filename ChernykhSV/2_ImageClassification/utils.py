"""вспомогательные функции работы с путями и изображениями."""

import os

import cv2 as cv
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def show_image(winname: str, image) -> None:
    """отображает изображение в отдельном окне до нажатия любой клавиши.

    Args:
        winname (str): заголовок окна отображения.
        image (_type_): изображение в формате массива opencv.

    Returns:
        None: ничего не возвращает, закрывает окна после ожидания клавиши.
    """

    cv.imshow(winname, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def read_image(path: str):
    """загружает изображение с диска в формате bgr с поддержкой кириллицы в пути.

    Args:
        path (str): путь к файлу изображения.

    Raises:
        ValueError: если передан пустой путь.
        FileNotFoundError: если не удалось прочитать или декодировать изображение.

    Returns:
        _type_: декодированное изображение в формате bgr.
    """

    if not path:
        raise ValueError("Путь пустой")

    # читаем байты через numpy, чтобы избежать проблем с не-ascii символами в путях
    data = np.fromfile(path, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать: {path}")
    return image


def is_file_image(path_to_file: str) -> bool:
    """проверяет, относится ли расширение файла к поддерживаемым форматам изображений.

    Args:
        path_to_file (str): путь к файлу.

    Returns:
        bool: true, если расширение входит в IMAGE_EXTENSIONS, иначе false.
    """

    # приводим расширение к нижнему регистру для сравнения без учета регистра
    ext = os.path.splitext(path_to_file)[1].lower()
    return ext in IMAGE_EXTENSIONS


def list_image_files(path_to_dir: str) -> list[str]:
    """возвращает отсортированный список путей ко всем изображениям в директории.

    Args:
        path_to_dir (str): путь к каталогу для поиска изображений.

    Returns:
        list[str]: список полных путей к найденным файлам изображений.
    """

    paths = []
    # сортируем имена файлов для детерминированного порядка обхода
    for file in sorted(os.listdir(path_to_dir)):
        path_to_image = os.path.join(path_to_dir, file)
        if os.path.isfile(path_to_image) and is_file_image(path_to_image):
            paths.append(path_to_image)
    return paths