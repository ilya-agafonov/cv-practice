"""Извлечение локальных признаков: классические дескрипторы (OpenCV) и нейросети (PyTorch)."""

import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np
import torch
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

logger = logging.getLogger(__name__)


class FeatureExtractor(ABC):
    """Абстрактный интерфейс извлечения локальных дескрипторов из изображения.

    Наследники регистрируются автоматически по атрибуту ``name``, после чего
    их можно создавать фабричным методом ``FeatureExtractor.create(name, ...)``.
    """

    name = None
    _registry = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name is not None:
            FeatureExtractor._registry[cls.name] = cls

    @classmethod
    def create(cls, name, **params):
        """Фабричный метод: создает экстрактор по его имени."""
        if name not in cls._registry:
            raise ValueError(f"Неизвестный метод '{name}'. Доступны: {cls.available()}")
        return cls._registry[name](**params)

    @classmethod
    def available(cls):
        return sorted(cls._registry)

    @abstractmethod
    def detect_and_compute(self, image):
        """Вычисляет локальные дескрипторы изображения.

        :param image: BGR-изображение (np.ndarray, uint8).
        :return: (keypoints, descriptors), где keypoints – список cv2.KeyPoint
                 в координатах исходного изображения, descriptors – np.ndarray
                 float32 размера N x D (N может быть 0).
        """

    @property
    @abstractmethod
    def descriptor_size(self):
        """Размерность D одного дескриптора после преобразования к float32."""
    # D — длина одного дескриптора. Фиксирована методом: 128/256/2048/1280.
    
    def get_params(self):
        #параметры конструктора— сохраняются в файл модели. При загрузке экстрактор пересоздаётся ТЕМ ЖЕ.
        return dict(self._params)


def resize_keep_aspect(image, max_side, interpolation=cv2.INTER_AREA):
    """Уменьшает изображение с сохранением пропорций, если большая сторона длиннее max_side."""
    # для SIFT/ORB: они работают с любым размером, но большие картинки — долго.
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Некорректное изображение для ресайза")

    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image

    scale = max_side / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    try:
        return cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    except cv2.error as e:
        logger.warning("Не удалось уменьшить изображение %dx%d: %s", w, h, e)
        return image


class ClassicalExtractor(FeatureExtractor):
    """Базовый класс классических детекторов/дескрипторов OpenCV."""

    def __init__(self, image_size=300, nfeatures=1000):
        self._params = {"image_size": image_size, "nfeatures": nfeatures}
        self.image_size = image_size
        self.detector = self._create_detector(nfeatures)

    @abstractmethod
    def _create_detector(self, nfeatures):
        pass #наследник создаёт cv2.SIFT_create / cv2.ORB_create

    def _postprocess(self, descriptors):
        return descriptors.astype(np.float32)

    def detect_and_compute(self, image):
        """Извлекает дескрипторы с защитой от сбоев памяти и битых файлов."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return [], np.empty((0, self.descriptor_size), dtype=np.float32)

        try: 
            #шаг 1: resize с сохранением пропорций (большая сторона ≤ image_size)
            resized = resize_keep_aspect(image, self.image_size, interpolation=cv2.INTER_AREA)
            if resized is None or resized.size == 0:
                return [], np.empty((0, self.descriptor_size), dtype=np.float32)
            #шаг 2: grayscale — SIFT/ORB работают с яркостью, не с цветом
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = self.detector.detectAndCompute(gray, None)
            #шаг 3: ключевые точки + дескрипторы
            if descriptors is None or len(keypoints) == 0:
                return [], np.empty((0, self.descriptor_size), dtype=np.float32)

            # Координаты ключевых точек возвращаем в масштабе исходного изображения
            h_orig, w_orig = image.shape[:2]
            h_res, w_res = resized.shape[:2]
            scale_x = w_orig / w_res
            scale_y = h_orig / h_res

            keypoints = [
                cv2.KeyPoint(
                    kp.pt[0] * scale_x, kp.pt[1] * scale_y,
                    kp.size * max(scale_x, scale_y), kp.angle,
                    kp.response, kp.octave, kp.class_id,
                )
                for kp in keypoints
            ]

            return keypoints, self._postprocess(descriptors)

        except cv2.error as e:
            logger.warning("OpenCV ошибка при обработке изображения: %s", e)
            return [], np.empty((0, self.descriptor_size), dtype=np.float32)
        except Exception as e:
            logger.warning("Общая ошибка обработки изображения: %s", e)
            return [], np.empty((0, self.descriptor_size), dtype=np.float32)


class SiftExtractor(ClassicalExtractor):
    """SIFT (Lowe, 2004): 128-мерные гистограммы ориентаций градиентов."""
    name = "sift"

    def __init__(self, image_size=640, nfeatures=1000, root_sift=True):
        # root_sift читается в _postprocess, но установим заранее — на всякий случай.
        self.root_sift = root_sift
        super().__init__(image_size=image_size, nfeatures=nfeatures)
        self._params["root_sift"] = root_sift

    def _create_detector(self, nfeatures):
        return cv2.SIFT_create(nfeatures=nfeatures)

    @property
    def descriptor_size(self):
        return 128

    def _postprocess(self, descriptors):
        descriptors = descriptors.astype(np.float32)
        if self.root_sift:
            descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-7
            descriptors = np.sqrt(descriptors)
        return descriptors


class OrbExtractor(ClassicalExtractor):
    """ORB: детектор FAST + повернутый бинарный дескриптор BRIEF."""
    name = "orb"

    def __init__(self, image_size=300, nfeatures=1000, fast_threshold=10):
        self.fast_threshold = fast_threshold
        super().__init__(image_size=image_size, nfeatures=nfeatures)
        self._params["fast_threshold"] = fast_threshold

    def _create_detector(self, nfeatures):
        return cv2.ORB_create(nfeatures=nfeatures, fastThreshold=self.fast_threshold)

    @property
    def descriptor_size(self):
        return 256

    def _postprocess(self, descriptors):
        return np.unpackbits(descriptors, axis=1).astype(np.float32)

class CnnExtractorBase(FeatureExtractor):
    """Базовый класс извлечения признаков со сверточного слоя CNN."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    default_layer = None

    def __init__(self, layer=None, input_size=320, device="auto", l2_normalize=True):
        # 1. Разрешаем имя слоя ДО построения модели.
        self.layer = self._resolve_layer(layer)
        self.input_size = input_size
        self.l2_normalize = l2_normalize
        self.device = self._resolve_device(device)
        self._params = {
            "layer": self.layer,
            "input_size": input_size,
            "device": str(self.device),
            "l2_normalize": l2_normalize,
        }

        # 2. Строим модель и проверяем, что слой в ней есть.
        model = self._build_model().eval()
        self._validate_layer(model, self.layer)

        # 3. Только теперь обрезаем граф по слою.
        # обрезает всё после layer .. — слои после не считаются.
        # Возвращает GraphModule, который при вызове отдаёт {"features": tensor}.
        self.model = create_feature_extractor(
            model, return_nodes={self.layer: "features"}
        ).to(self.device)
        self._descriptor_size = None

    @classmethod
    def _resolve_layer(cls, layer):
        """Возвращает явно заданный слой или default_layer наследника."""
        resolved = layer or cls.default_layer
        if not resolved:
            raise ValueError(
                f"Для {cls.name} не задан слой извлечения признаков. "
                f"Передайте --layer или определите default_layer в классе."
            )
        return resolved

    @staticmethod
    def _validate_layer(model, layer):
        """Проверяет, что слой существует в модели, до загрузки весов."""
        try:
            create_feature_extractor(model, return_nodes={layer: "features"})
        except Exception as e:
            raise ValueError(
                f"Слой '{layer}' не найден в модели {type(model).__name__}. "
                f"Проверьте имя (например, 'layer4' для ResNet-50, "
                f"'features.8' для EfficientNet-B0)."
            ) from e

    @staticmethod
    def _resolve_device(device):
        cuda_ok = torch.cuda.is_available()
        if device == "auto":
            device = "cuda" if cuda_ok else "cpu"
        elif device.startswith("cuda") and not cuda_ok:
            reason = (
                "установлена CPU-сборка PyTorch" if torch.version.cuda is None
                else "видеокарта с поддержкой CUDA не найдена"
            )
            logger.warning("CUDA недоступна (%s), используется CPU", reason)
            device = "cpu"
        logger.info("Устройство PyTorch: %s", device)
        return torch.device(device)

    @abstractmethod
    def _build_model(self):
        """Создаёт модель torchvision с весами ImageNet."""
        pass

    # каждый канал приведён к «среднее ≈ 0, разброс ≈ 1». Именно в таком виде сеть видела данные при обучении на ImageNet.
    def preprocess(self, image):
        resized = cv2.resize(
            image, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC
        )
        blob = cv2.dnn.blobFromImage(
            resized, scalefactor=1.0 / 255, swapRB=True, crop=False
        )
        return (blob - self.MEAN) / self.STD

    def detect_and_compute(self, image): 
        """Прогоняет картинку через усечённую сеть и превращает карту признаков в дескрипторы."""
        blob = self.preprocess(image)
        with torch.no_grad():
            # карта признаков layer ...
            features = self.model(torch.from_numpy(blob).to(self.device))["features"]
        features = features[0].cpu().numpy() #убрать партию (число картинок)
        c, fh, fw = features.shape
        # «вытягивает» пространственные оси h и w в одну ось длиной h·w = 100.
        # Было: 2048×10×10 — три измерения. Стало: 2048×100 — два измерения.
        # Т транспонир-е Теперь каждая строка — это дескриптор одной клетки:
        descriptors = features.reshape(c, fh * fw).T.astype(np.float32)
        if self.l2_normalize:
            descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-7
        self._descriptor_size = c

        # Ключевые точки» — центры клеток сетки
        #для CNN нет ключевых точек в смысле SIFT. Но интерфейс detect_and_compute един для всех экстракторов — он должен вернуть (keypoints, descriptors). Поэтому создаются фиктивные точки — центры клеток сетки в координатах исходной картинки.
        h, w = image.shape[:2]
        cell_w, cell_h = w / fw, h / fh
        keypoints = [
            cv2.KeyPoint((j + 0.5) * cell_w, (i + 0.5) * cell_h, min(cell_w, cell_h))
            for i in range(fh) for j in range(fw)
        ]
        return keypoints, descriptors

    @property
    def descriptor_size(self):
        if self._descriptor_size is None:
            self.detect_and_compute(
                np.zeros((self.input_size, self.input_size, 3), np.uint8)
            )
        return self._descriptor_size

class ResNet50Extractor(CnnExtractorBase):
    """ResNet-50, веса ImageNet. Слой по умолчанию — последний residual-блок."""
    name = "resnet50"
    default_layer = "layer4"

    def _build_model(self):
        return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)


class EfficientNetB0Extractor(CnnExtractorBase):
    """EfficientNet-B0, веса ImageNet. Слой по умолчанию — последняя свертка перед классификатором."""
    name = "efficientnet_b0"
    default_layer = "features.8"

    def _build_model(self):
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
