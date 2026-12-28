from abc import ABC, abstractmethod

import cv2
import numpy as np


class FeatureExtractor(ABC):
    layer = None

    @abstractmethod
    def detect_and_compute(self, image):
        pass
        
    @staticmethod
    def create(name, layer=None):
        if name == "resnet18":
            return ResNetExtractor(layer)
        if name == "mobilenet":
            return MobileNetExtractor(layer)
        if layer is not None:
            raise ValueError("--layer доступен только для resnet18 и mobilenet.")
        return {"sift": SiftExtractor, "orb": OrbExtractor}[name]()


class ClassicalExtractor(FeatureExtractor):
    @abstractmethod
    def make_detector(self):
        pass

    def __init__(self):
        self.detector = self.make_detector()

    def detect_and_compute(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = min(1, 800 / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)),
                                     max(1, round(gray.shape[0] * scale))),
                              interpolation=cv2.INTER_AREA)
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            descriptors = np.empty((0, self.detector.descriptorSize()), np.uint8)
        return self.convert(descriptors)

    def convert(self, descriptors):
        return descriptors.astype(np.float32)


class SiftExtractor(ClassicalExtractor):
    # SIFT делит окрестность ключевой точки на 4 * 4 ячейки.
    # Для каждой ячейки SIFT строит гистограмму по 8 направлениям градиента яркости.
    # Чем больше величина градиента, тем больше его вклад в гистограмму.
    # Длина дескриптора — 4 * 4 * 8 = 128 значений.
    def make_detector(self):
        return cv2.SIFT_create(nfeatures=400)


class OrbExtractor(ClassicalExtractor):
    # ORB сравнивает яркость в 256 парах точек с учётом ориентации ключевой точки.
    # Каждое сравнение даёт один бит. OpenCV хранит 256 бит в 32 байтах.
    def make_detector(self):
        return cv2.ORB_create(nfeatures=400)

    # Распаковываем биты, чтобы K-means учитывал каждое сравнение отдельно.
    def convert(self, descriptors):
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    @abstractmethod
    def build_network(self):
        pass

    def __init__(self, layer=None):
        self.layer = self.default_layer if layer is None else layer
        self.network, self.transform = self.build_network()
        self.network.eval()

    def detect_and_compute(self, image):
        import torch
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            feature_map = self.network(self.transform(rgb).unsqueeze(0))[0]
        # Каждая строка содержит значения всех каналов в одной позиции карты признаков.
        return feature_map.flatten(1).T.contiguous().numpy()


class ResNetExtractor(CnnExtractorBase):
    # Для входа 224 * 224 слой layer3 выдаёт карту 14 * 14 с 256 каналами.
    # Получаем 196 дескрипторов по 256 значений.
    default_layer = "layer3"

    def build_network(self):
        if self.layer not in ("layer1", "layer2", "layer3", "layer4"):
            raise ValueError("Для resnet18 выберите --layer layer1, layer2, layer3 или layer4.")

        from torch import nn
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        network = resnet18(weights=weights)
        blocks = []
        for name, block in network.named_children():
            blocks.append(block)
            if name == self.layer:
                break
        return nn.Sequential(*blocks), weights.transforms()


class MobileNetExtractor(CnnExtractorBase):
    # Для входа 224 * 224 весь блок features выдаёт карту 7 * 7 с 576 каналами.
    # Получаем 49 дескрипторов по 576 значений.
    default_layer = "features"

    def build_network(self):
        if self.layer != "features" and self.layer not in {f"features.{i}" for i in range(13)}:
            raise ValueError("Для mobilenet выберите --layer features или features.0 … features.12.")

        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        network = mobilenet_v3_small(weights=weights)
        blocks = network.features
        if self.layer != "features":
            index = int(self.layer.split(".")[1])
            blocks = blocks[:index + 1]
        return blocks, weights.transforms()
