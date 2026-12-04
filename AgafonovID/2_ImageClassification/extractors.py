"""Извлечение локальных дескрипторов классическими методами и CNN."""

import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def resize_keep_aspect(image: np.ndarray, max_side: int) -> np.ndarray:
    """Уменьшает изображение, сохраняя пропорции, если сторона больше max_side."""
    if max_side <= 0:
        return image
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


class FeatureExtractor(ABC):
    """Базовый интерфейс извлечения дескрипторов из изображения."""

    name: str

    @staticmethod
    def create(name: str, **params) -> "FeatureExtractor":
        """Фабричный метод: создаёт экстрактор по имени."""
        if name not in EXTRACTORS:
            raise ValueError(
                f"Неизвестный экстрактор: {name}. "
                f"Доступны: {', '.join(sorted(EXTRACTORS))}"
            )
        params = {key: value for key, value in params.items() if value is not None}
        return EXTRACTORS[name](**params)

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Возвращает матрицу дескрипторов N x D (float32)."""

    @abstractmethod
    def get_params(self) -> dict:
        """Возвращает параметры для сохранения/восстановления экстрактора."""


class ClassicalExtractor(FeatureExtractor):
    """Общая обвязка для классических локальных признаков OpenCV."""

    descriptor_size: int

    def __init__(self, image_size: int = 640, nfeatures: int = 1000) -> None:
        if image_size <= 0:
            raise ValueError("image_size должен быть положительным")
        if nfeatures <= 0:
            raise ValueError("nfeatures должен быть положительным")
        self.image_size = image_size
        self.nfeatures = nfeatures
        self.detector = self.create_detector()

    @abstractmethod
    def create_detector(self):
        """Создаёт детектор/дескриптор OpenCV."""

    def postprocess(self, descriptors: np.ndarray) -> np.ndarray:
        """Постобработка дескрипторов OpenCV."""
        return descriptors.astype(np.float32)

    def get_params(self) -> dict:
        return {"image_size": self.image_size, "nfeatures": self.nfeatures}

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(
            resize_keep_aspect(image, self.image_size), cv2.COLOR_BGR2GRAY
        )
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return np.empty((0, self.descriptor_size), dtype=np.float32)
        return self.postprocess(descriptors)


class SiftExtractor(ClassicalExtractor):
    """SIFT + RootSIFT-нормализация (128 признаков)."""

    name = "sift"
    descriptor_size = 128

    def create_detector(self):
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def postprocess(self, descriptors: np.ndarray) -> np.ndarray:
        descriptors = descriptors.astype(np.float32)
        descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-7
        return np.sqrt(descriptors)


class OrbExtractor(ClassicalExtractor):
    """ORB с разворачиванием 32-байтовых бинарных дескрипторов в 256 float-признаков.

    K-средних в scikit-learn работает с евклидовым расстоянием, поэтому
    бинарные дескрипторы ORB приводятся к векторам из 0/1. Это приближение:
    строго для бинарных признаков больше подходит расстояние Хэмминга
    (K-medoids / Hamming), но в рамках BoW с K-средних такой вариант
    остаётся работоспособным и совместимым с общим пайплайном.
    """

    name = "orb"
    descriptor_size = 256

    def create_detector(self):
        return cv2.ORB_create(nfeatures=self.nfeatures, fastThreshold=10)

    def postprocess(self, descriptors: np.ndarray) -> np.ndarray:
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    """Общая обвязка для извлечения признаков с заданного слоя CNN."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        layer: str,
        input_size: int = 224,
        device: str = "auto",
    ) -> None:
        import torch
        from torchvision.models.feature_extraction import create_feature_extractor

        if input_size < 32:
            raise ValueError("input_size должен быть не меньше 32")

        self.torch = torch
        self.layer = layer
        self.input_size = input_size

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("Запрошен device=cuda, но CUDA недоступна")

        model = self.build_model().eval()
        try:
            self.model = create_feature_extractor(
                model, return_nodes=[self.layer]
            ).to(self.device).eval()
        except ValueError as error:
            raise ValueError(
                f"В модели {self.name} нет слоя {self.layer}"
            ) from error

        logger.info(
            "CNN %s: слой %s, вход %dx%d, устройство %s",
            self.name,
            self.layer,
            self.input_size,
            self.input_size,
            self.device,
        )

    @abstractmethod
    def build_model(self):
        """Создаёт модель torchvision с весами ImageNet."""

    def get_params(self) -> dict:
        return {
            "layer": self.layer,
            "input_size": self.input_size,
            "device": str(self.device),
        }

    def preprocess(self, image: np.ndarray) -> "object":
        """Resize + center crop + RGB + ImageNet-нормализация."""
        h, w = image.shape[:2]
        scale = (self.input_size + 32) / min(h, w)
        new_w = max(self.input_size, int(round(w * scale)))
        new_h = max(self.input_size, int(round(h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

        x0 = (new_w - self.input_size) // 2
        y0 = (new_h - self.input_size) // 2
        cropped = resized[
            y0 : y0 + self.input_size, x0 : x0 + self.input_size
        ]

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self.MEAN) / self.STD
        tensor = self.torch.from_numpy(
            normalized.transpose(2, 0, 1).copy()
        ).unsqueeze(0)
        return tensor.float()

    def get_layer_output(self, image: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            outputs = self.model(self.preprocess(image).to(self.device))
        return outputs[self.layer][0].detach().cpu().numpy()

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        feature_map = self.get_layer_output(image)

        if feature_map.ndim == 3:
            channels, height, width = feature_map.shape
            descriptors = feature_map.reshape(channels, height * width).T
        elif feature_map.ndim == 2:
            descriptors = (
                feature_map.reshape(1, -1)
                if feature_map.shape[0] == 1
                else feature_map.T
            )
        elif feature_map.ndim == 1:
            descriptors = feature_map.reshape(1, -1)
        else:
            raise ValueError(
                f"Неожиданная размерность выхода слоя: {feature_map.shape}"
            )

        descriptors = descriptors.astype(np.float32)
        norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
        descriptors /= norms + 1e-7
        return descriptors


class ResNet18Extractor(CnnExtractorBase):
    """ResNet18, слой layer4 (512 признаков, карта 7x7 при входе 224)."""

    name = "resnet18"

    def __init__(
        self,
        layer: str = "layer4",
        input_size: int = 224,
        device: str = "auto",
    ) -> None:
        super().__init__(layer=layer, input_size=input_size, device=device)

    def build_model(self):
        from torchvision.models import ResNet18_Weights, resnet18

        return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


class EfficientNetB0Extractor(CnnExtractorBase):
    """EfficientNet-B0, слой features.8 (1280 признаков, карта 7x7 при входе 224)."""

    name = "efficientnet_b0"

    def __init__(
        self,
        layer: str = "features.8",
        input_size: int = 224,
        device: str = "auto",
    ) -> None:
        super().__init__(layer=layer, input_size=input_size, device=device)

    def build_model(self):
        from torchvision.models import (
            EfficientNet_B0_Weights,
            efficientnet_b0,
        )

        return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)


EXTRACTORS = {
    extractor.name: extractor
    for extractor in (
        SiftExtractor,
        OrbExtractor,
        ResNet18Extractor,
        EfficientNetB0Extractor,
    )
}

CLASSICAL = ("sift", "orb")
