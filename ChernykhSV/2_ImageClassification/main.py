"""Основной файл запуска программы."""

import argparse
import csv

import cv2
import joblib # для command-line interface
import transform_image
import numpy as np
import time
import os


from BagOfWords import BoW
import transform_image
import logging
from dataloader import LandmarksDataLoader
from utils import read_image
from transform_image import FeatureExtractor
from visualization import plot_histogram, visualize_image_with_histogram

logger = logging.getLogger(__name__)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def default_model_path(args)-> str:
    """Создает имя для модели по ее параметрам.

    Args:
        args (_type_): принимает входные параметры программы.

    Returns:
        str: имя модели. пример: "путь/models/sift_svm_k100"
    """
    file_name = (
        f"{args.extractor}{_layer_tag(args.layer)}_"
        f"{args.classifier}_k{args.vocab_size}.joblib"
    )
    return os.path.join(SCRIPT_DIR, "models", file_name)

def _layer_tag(layer_name: str | None) -> str:
    """добавляет суффикс к имени модели, если указан слой остановки для нейросетевого экстрактора"""
    if not layer_name:
        return ""
    safe = layer_name.replace(".", "_")
    return f"_{safe}"


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="CompVisionLab2",
        description="Классификатор достопримечательностей методом BoW",
    )

    parser.add_argument("-m", "--mode", required=True,
                        choices=["train", "test", "predict"],
                        help="Режим работы")

    # общие
    parser.add_argument("--extractor", default="sift",
                    choices=["sift", "kaze", "resnet50", "mobilenet_v3", "eva02"],
                    help="Метод извлечения дескрипторов")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Устройство для CNN-экстракторов "
                             "(auto: cuda если доступно, иначе cpu). "
                             "SIFT/KAZE всегда на CPU")
    parser.add_argument("--classifier", default="svm",
                        choices=["svm", "logreg", "rf"],
                        help="Тип классификатора")
    parser.add_argument("--vocab-size", dest="vocab_size", type=int, default=500,
                        help="Число визуальных слов K")
    parser.add_argument("--max-descriptors", dest="max_descriptors", type=int,
                        default=500_000,
                        help="Лимит дескрипторов для K-means")
    parser.add_argument("--random-state", dest="random_state", type=int,
                        default=42)
    parser.add_argument("--model-path", dest="model_path", default=None,
                        help="Путь к модели. По умолчанию: models/<extractor>_<classifier>_k<K>.joblib")
    parser.add_argument("--layer",
                        default=None,
                        help="Слой остановки для нейросетевых экстракторов "
                            "(resnet50: layer1..layer4; mobilenet_v3: features.0..features.16; "
                            "eva02: blocks.0..blocks.11 или 0..11). "
                            "По умолчанию — слой по умолчанию конкретного экстрактора.",
                        )

    # train / test
    parser.add_argument("--data-root", "-d", default="Dataset",
                        help="Корень датасета (train, test)")
    parser.add_argument("--sources", nargs="+",
                        default=["NNSUDataset", "ExtDataset"],
                        choices=["NNSUDataset", "ExtDataset"],
                        help="Источники данных (train, test)")

    # predict
    parser.add_argument("--image", "-i", default=None,
                        help="Путь к изображению (predict)")
    parser.add_argument("--output-dir", "-o", default="predict_results",
                        help="Куда сохранять PNG/CSV (predict, test)")

    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()




def extract_descriptors_for_dataset(extractor, paths: list[str]) -> list[np.ndarray]:
    """извлекает дескрипторы из всех изображений набора.

    Args:
        extractor (_type_): экстрактор признаков с методом detect_and_compute.
        paths (list[str]): список путей к файлам изображений.

    Returns:
        list[np.ndarray]: список массивов дескрипторов для каждого изображения.
    """

    total_path = len(paths)
    descriptor_list = []
    start_time = time.perf_counter()

    # проходимся по всем путям к изображениям и собираем дескрипторы
    for i, path in enumerate(paths):
        try:
            image = read_image(path)
            # ключевые точки здесь не нужны, берем только матрицу дескрипторов
            _, descriptors = extractor.detect_and_compute(image)
        except (FileNotFoundError, ValueError) as error:
            # пропускаем поврежденные или отсутствующие файлы без остановки цикла
            logger.warning("Пропуск %s, %s", path, error)
            descriptors = np.empty((0, 0), dtype=np.float32)

        # сохраняем результат в порядке исходного списка paths
        descriptor_list.append(descriptors)

        # логируем прогресс каждые 100 шагов и на последней итерации
        if (i + 1) % 100 == 0 or (i + 1) == total_path:
            time_iter = time.perf_counter() - start_time
            logger.info("Обработано %d / %d (%.1f c)", i + 1, total_path, time_iter)

    return descriptor_list


def run_train(args) -> None:
    """запускает полный цикл обучения модели bag-of-words на выборке trainval.

    Args:
        args (_type_): параметры запуска обучения (пути, экстрактор, устройство, гиперпараметры bow и классификатора).

    Returns:
        None: ничего не возвращает, сохраняет обученную модель на диск.
    """

    # загружаем пути к картинкам датасета и их разметку
    loader = LandmarksDataLoader(args.data_root, args.sources)
    paths, labels = loader.load("trainval")
    logger.info(
        "Тренировочная выборка: %d изображений, %d классов",
        len(paths),
        len(loader.class_names),
    )

    # создаем экстрактор признаков и выводим устройство выполнения, если оно задано
    extractor = _create_extractor(args.extractor, args.device, args.layer)
    if hasattr(extractor, "_device"):
        logger.info("Экстрактор на устройстве: %s", extractor._device)

    # загружаем закэшированные дескрипторы или вычисляем их заново для trainval
    descriptor_list = load_or_extract_descriptors(
        extractor, args.extractor, "trainval", paths, layer_name=args.layer
    )

    # инициализируем пайплайн bag-of-words и классификатор
    bow = BoW(
        extractor=args.extractor,
        vocab_size=args.vocab_size,
        max_descriptors=args.max_descriptors,
        classifier=args.classifier,
        random_state=args.random_state,
    )

    # строим словарь визуальных слов кластеризацией собранных дескрипторов
    logger.info("Построение словаря (K=%d)...", args.vocab_size)
    start = time.perf_counter()
    bow.build_vocabulary(descriptor_list)
    logger.info("Словарь построен за %.1f с", time.perf_counter() - start)

    # переводим наборы дескрипторов каждого изображения в гистограммы визуальных слов
    logger.info("Вычисление гистограмм...")
    start = time.perf_counter()
    histograms = bow.calculate_histograms(descriptor_list)
    logger.info("Гистограммы готовы за %.1f с", time.perf_counter() - start)

    # сопоставляем числовые метки со строковыми именами классов и обучаем классификатор
    logger.info("Обучение классификатора %r...", args.classifier)
    start = time.perf_counter()
    labels_names = [loader.class_names[i] for i in labels]
    bow.train(histograms, labels_names)
    logger.info("Классификатор обучен за %.1f с", time.perf_counter() - start)

    # создаем целевую директорию при необходимости и сохраняем модель
    model_path = args.model_path or default_model_path(args)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    bow.save_model(model_path)
    logger.info("Модель сохранена: %s", model_path)


def run_test(args) -> None:
    """оценивает точность модели на тестовой выборке и сохраняет результаты.

    Args:
        args (_type_): параметры запуска тестирования из argparse (model_path, data_root, sources, output_dir, device).

    Returns:
        None: ничего не возвращает, логирует метрики и записывает файлы отчетов.
    """

    # проверяем наличие файла модели и загружаем ее
    model_path = args.model_path or default_model_path(args)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. "
            f"Сначала обучите: python main.py --mode train ..."
        )
    bow = BoW.load_model(model_path)
    logger.info(
        "Модель загружена: %s (экстрактор %s, классификатор %s, K=%d)",
        model_path,
        bow.extractor_name,
        bow.classifier_name,
        bow.vocab_size,
    )

    # загружаем тестовые данные и проверяем совпадение классов с обученной моделью
    loader = LandmarksDataLoader(args.data_root, args.sources)
    if loader.class_names != bow._class_names:
        raise ValueError(
            f"Классы датасета не совпадают с классами модели.\n"
            f"Датасет: {loader.class_names}\n"
            f"Модель:  {bow._class_names}"
        )
    paths, labels = loader.load("test")
    logger.info(
        "Тестовая выборка: %d изображений, %d классов",
        len(paths),
        len(loader.class_names),
    )

    # извлекаем дескрипторы, строим гистограммы и получаем предсказания классов
    extractor = _create_extractor(bow.extractor_name, args.device, args.layer)
    descriptor_list = load_or_extract_descriptors(
        extractor, bow.extractor_name, "test", paths, layer_name=args.layer
    )

    logger.info("Вычисление гистограмм...")
    histograms = bow.calculate_histograms(descriptor_list)

    logger.info("Предсказание...")
    predictions = bow.predict(histograms)

    # считаем общую точность на тестовой выборке
    labels_names = [loader.class_names[i] for i in labels]
    correct = sum(p == t for p, t in zip(predictions, labels_names))
    accuracy = correct / len(labels_names) if labels_names else 0.0
    logger.info(
        "Точность (accuracy): %.4f (%d / %d)", accuracy, correct, len(labels_names)
    )
    print(f"Accuracy: {accuracy:.4f}")

    # считаем и логируем точность по каждому классу
    logger.info("Точность по классам:")
    for cls in loader.class_names:
        indices = [i for i, t in enumerate(labels_names) if t == cls]
        if not indices:
            continue
        cls_correct = sum(predictions[i] == cls for i in indices)
        cls_acc = cls_correct / len(indices)
        logger.info("  %-40s %.3f (%d изображений)", cls, cls_acc, len(indices))

    # сохраняем построчные предсказания в csv
    os.makedirs(args.output_dir, exist_ok=True)
    model_tag = os.path.splitext(os.path.basename(model_path))[0]
    csv_path = _unique_path(os.path.join(args.output_dir, f"test_{model_tag}.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "predicted", "correct"])
        for path, true, pred in zip(paths, labels_names, predictions):
            writer.writerow(
                [os.path.relpath(path, args.data_root), true, pred, int(true == pred)]
            )
    logger.info("Результаты сохранены: %s", csv_path)

    # сохраняем текстовый отчет с общими и поклассовыми метриками
    report_path = _unique_path(
        os.path.join(args.output_dir, f"test_{model_tag}_report.txt")
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Модель:        {model_path}\n")
        f.write(f"Экстрактор:    {bow.extractor_name}\n")
        f.write(f"Классификатор: {bow.classifier_name}\n")
        f.write(f"K (словарь):   {bow.vocab_size}\n")
        f.write(
            f"Тест:          {len(paths)} изображений, {len(loader.class_names)} классов\n"
        )
        f.write(f"\n{'Accuracy:':<15} {accuracy:.4f}  ({correct} / {len(labels_names)})\n")
        f.write("\nТочность по классам:\n")
        for cls in loader.class_names:
            indices = [i for i, t in enumerate(labels_names) if t == cls]
            if not indices:
                continue
            cls_correct = sum(predictions[i] == cls for i in indices)
            cls_acc = cls_correct / len(indices)
            f.write(f"  {cls:<42} {cls_acc:.3f}  ({len(indices)} изображений)\n")
    logger.info("Отчёт сохранён: %s", report_path)



def _unique_path(path: str) -> str:
    """возвращает свободный путь к файлу, добавляя суффикс _1, _2 и т.д. при совпадении имен.

    Args:
        path (str): желаемый путь к файлу.

    Returns:
        str: путь к несуществующему файлу на диске.
    """

    # если файл еще не создан, используем исходный путь без изменений
    if not os.path.exists(path):
        return path

    # подбираем первый свободный индекс перед расширением файла
    base, ext = os.path.splitext(path)
    counter = 1
    while os.path.exists(f"{base}_{counter}{ext}"):
        counter += 1
    return f"{base}_{counter}{ext}"


# каталог кэша рядом со скриптом для промежуточных артефактов
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")



def default_cache_path(extractor_name: str, split: str, max_side: int = 800, layer_name: str | None = None,) -> str:
    """формирует путь к файлу кэша дескрипторов для заданного экстрактора и выборки.

    Args:
        extractor_name (str): имя экстрактора признаков.
        split (str): название выборки (например, trainval или test).
        max_side (int): суффикс максимального размера стороны в имени файла кэша.
        layer_name (str | None): имя слоя остановки для нейросетевых экстракторов (если задано, добавляется в имя файла).

    Returns:
        str: полный путь к joblib-файлу кэша.
    """

    # формируем стандартное имя файла кэша внутри каталога CACHE_DIR
    return os.path.join(CACHE_DIR, f"{extractor_name}{_layer_tag(layer_name)}_{split}_m{max_side}.joblib",)


def load_or_extract_descriptors(
    extractor,
    extractor_name: str,
    split: str,
    paths: list[str],
    layer_name: str | None = None,
) -> list[np.ndarray]:
    """загружает дескрипторы из кэша или извлекает их заново и сохраняет на диск.

    Args:
        extractor (_type_): экстрактор признаков с методом detect_and_compute.
        extractor_name (str): имя экстрактора для формирования пути кэша.
        split (str): название выборки данных.
        paths (list[str]): список путей к изображениям.

    Returns:
        list[np.ndarray]: список матриц дескрипторов для каждого изображения.
    """

    cache_path = default_cache_path(extractor_name, split, layer_name=layer_name)

    # проверяем наличие файла кэша и совпадение списка путей
    if os.path.isfile(cache_path):
        logger.info("Кэш найден: %s", cache_path)
        cached = joblib.load(cache_path)

        # возвращаем закэшированные дескрипторы только при полном совпадении путей
        if cached["paths"] == paths:
            logger.info(
                "Загрузка из кэша: %s (%d изображений)",
                cache_path,
                len(paths),
            )
            return cached["descriptors"]

        logger.warning(
            "Кэш устарел (пути не совпадают): было %d, стало %d - пересчет",
            len(cached["paths"]),
            len(paths),
        )
    else:
        logger.info(
            "Кэш не найден: %s - извлекаем дескрипторы с нуля",
            cache_path,
        )

    # извлекаем дескрипторы заново для всех путей
    descriptor_list = extract_descriptors_for_dataset(extractor, paths)

    # сохраняем списки путей и дескрипторов в сжатый joblib-файл
    os.makedirs(CACHE_DIR, exist_ok=True)
    joblib.dump(
        {"paths": paths, "descriptors": descriptor_list},
        cache_path,
        compress=3,
    )
    logger.info(
        "Дескрипторы сохранены в кэш: %s (%d изображений, %.1f МБ)",
        cache_path,
        len(paths),
        os.path.getsize(cache_path) / 1e6,
    )
    return descriptor_list


def run_predict(args) -> None:
    """классифицирует одно изображение обученной моделью bow и сохраняет визуализацию.

    Args:
        args (_type_): параметры запуска из argparse (image, model_path, output_dir, device).

    Returns:
        None: ничего не возвращает, выводит предсказание и сохраняет графики в output_dir.
    """

    # проверяем, что передан путь к входному изображению
    if args.image is None:
        raise ValueError("Для режима predict необходимо указать --image")

    # проверяем наличие файла модели и загружаем модель bow
    model_path = args.model_path or default_model_path(args)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. "
            f"Сначала обучите: python main.py --mode train ..."
        )
    bow = BoW.load_model(model_path)
    logger.info(
        "Модель загружена: %s (экстрактор %s, K=%d)",
        model_path,
        bow.extractor_name,
        bow.vocab_size,
    )

    # читаем входное изображение и логируем его разрешение
    image = read_image(args.image)
    logger.info("Изображение: %s (%dx%d)", args.image, image.shape[1], image.shape[0])

    # извлекаем ключевые точки и дескрипторы выбранным экстрактором
    extractor = _create_extractor(bow.extractor_name, args.device, args.layer)
    keypoints, descriptors = extractor.detect_and_compute(image)
    logger.info("Найдено дескрипторов: %d", len(descriptors))

    # предупреждаем, если дескрипторов нет и гистограмма получится нулевой
    if len(descriptors) == 0:
        logger.warning(
            "На изображении не найдено ни одного дескриптора - "
            "гистограмма будет нулевой"
        )

    # строим гистограмму визуальных слов и получаем предсказанный класс
    histogram = bow.calculate_histogram(descriptors)
    predicted_class = bow.predict(histogram)
    print(f"Предсказанный класс: {predicted_class}")
    logger.info("Предсказанный класс: %s", predicted_class)

    # формируем пути для сохранения графиков гистограммы и итоговой визуализации
    os.makedirs(args.output_dir, exist_ok=True)
    image_tag = os.path.splitext(os.path.basename(args.image))[0]
    model_tag = os.path.splitext(os.path.basename(model_path))[0]

    histogram_path = os.path.join(args.output_dir, f"{image_tag}_{model_tag}_hist.png")
    combined_path = os.path.join(args.output_dir, f"{image_tag}_{model_tag}_result.png")

    # сохраняем график гистограммы и совмещенную визуализацию с предсказанием
    plot_histogram(
        histogram,
        title=f"BoW-гистограмма ({bow.extractor_name}, K={bow.vocab_size})",
        save_path=histogram_path,
    )
    visualize_image_with_histogram(
        image,
        histogram,
        predicted_class=predicted_class,
        keypoints=None,  # @todo поменять на keypoints, с ними появляются кружки на изображении
        save_path=combined_path,
    )
    logger.info("Сохранено: %s, %s", histogram_path, combined_path)


def _create_extractor(name: str, device: str = "auto", layer_name: str | None = None,) -> FeatureExtractor:
    """создает экстрактор признаков, передавая device и layer_name моделям на pytorch."""
    normalized_name = name.lower()
    cnn_extractors = {"resnet50", "mobilenet_v3", "eva02"}

    if normalized_name in cnn_extractors:
        kwargs = {"device": device}
        if layer_name is not None:
            kwargs["layer_name"] = layer_name
        logger.info(
            "Создание %s на устройстве %s (layer=%s)",
            normalized_name,
            device,
            layer_name or "default",
        )
        return FeatureExtractor.create(normalized_name, **kwargs)

    return FeatureExtractor.create(normalized_name)

def main():
    args = cli_argument_parser()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    import torch
    logger.info(
        "PyTorch: %s, HIP: %s, CUDA/ROCm доступно: %s",
        torch.__version__,
        getattr(torch.version, "hip", None),
        torch.cuda.is_available(),
    )
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    

    if args.mode == "train":
        run_train(args)
    elif args.mode == "test":
        run_test(args)
    elif args.mode == "predict":
        run_predict(args)


if __name__ == "__main__":
    import sys
    sys.exit(main()) 