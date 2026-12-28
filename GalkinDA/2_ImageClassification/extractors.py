"""Извлекает локальные дескрипторы из RGB-изображения."""
from abc import ABC, abstractmethod
from pathlib import Path
import logging
import cv2
import numpy as np


class FeatureExtractor(ABC):
    """Задаёт общий интерфейс для извлечения локальных дескрипторов."""

    @abstractmethod
    def detect_and_compute(self, image):
        """Возвращает дескрипторы изображения в виде массива (число дескрипторов, размерность)."""
        pass

    @staticmethod
    def create(name, n_features=300, device='cpu', weights_dir='weights', *, layer=None, input_size=None):
        """Создаёт экстрактор с указанным именем и параметрами."""
        if name in {'sift', 'orb'} and (layer is not None or input_size is not None):
            raise ValueError('Слой и размер входа можно указать только для CNN')
        if name == 'sift':
            return SiftExtractor(n_features)
        if name == 'orb':
            return OrbExtractor(n_features)
        if name == 'resnet18':
            return ResNetExtractor(weights_dir, device, layer=layer, input_size=input_size)
        if name == 'mobilenetv2':
            return MobileNetExtractor(weights_dir, device, layer=layer, input_size=input_size)
        raise ValueError(f'Неизвестный экстрактор: {name}')


class ClassicalExtractor(FeatureExtractor):
    """Извлекает признаки из полутонового изображения с помощью OpenCV."""

    def detect_and_compute(self, image):
        """Находит ключевые точки и возвращает их дескрипторы."""
        _, descriptors = self.detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        if descriptors is None:
            return np.empty((0, self.dimension), dtype=np.float32)
        return descriptors[:self.n_features].astype(np.float32)

    @abstractmethod
    def __init__(self, n_features=300):
        """Сохраняет максимальное число дескрипторов изображения."""
        if n_features < 1:
            raise ValueError('Число признаков должно быть положительным')
        self.n_features = n_features


class SiftExtractor(ClassicalExtractor):
    """Извлекает 128-мерные дескрипторы SIFT."""
    dimension = 128

    def __init__(self, n_features=300):
        """Создаёт детектор SIFT с ограничением числа признаков."""
        super().__init__(n_features)
        self.detector = cv2.SIFT_create(nfeatures=n_features)


class OrbExtractor(ClassicalExtractor):
    """Описывает каждую ключевую точку ORB вектором из 32 байтов."""
    dimension = 32

    def __init__(self, n_features=300):
        """Создаёт детектор ORB с ограничением числа признаков."""
        super().__init__(n_features)
        self.detector = cv2.ORB_create(nfeatures=n_features)


class CnnExtractorBase(FeatureExtractor):
    """Загружает свёрточную сеть и извлекает локальные дескрипторы из её карты признаков."""

    default_input_size = 224
    default_resize_size = 256

    @abstractmethod
    def architecture(self):
        """Возвращает функцию создания сети и описание предобученных весов."""

    def __init__(self, weights_dir='weights', device='cpu', *, layer=None, input_size=None):
        """Настраивает предобработку и извлечение карты признаков выбранного слоя."""
        import torch
        from torchvision import transforms
        from torchvision.models.feature_extraction import create_feature_extractor

        self.torch = torch
        self.input_size = self.default_input_size if input_size is None else input_size
        if self.input_size <= 0:
            raise ValueError('Размер входа CNN должен быть положительным')

        resize_size = round(self.input_size * self.default_resize_size / self.default_input_size)
        self.transform = transforms.Compose([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.CenterCrop(self.input_size),
            transforms.PILToTensor(),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        factory, weights = self.architecture()
        self.weights_path = Path(weights_dir) / Path(weights.url).name
        if not self.weights_path.is_file():
            raise FileNotFoundError(f'Файл весов CNN не найден: {self.weights_path}. Запустите python download_weights.py '
                                    'на компьютере с интернетом и скопируйте папку weights.')
        self.layer = layer if layer is not None else self.default_layer
        self.device = device
        model = factory(weights=None)
        try:
            model.get_submodule(self.layer)
        except AttributeError as exc:
            raise ValueError(f'В {type(model).__name__} нет слоя {self.layer!r}') from exc
        model.load_state_dict(torch.load(self.weights_path, map_location='cpu', weights_only=True), strict=True)
        self.model = create_feature_extractor(model.eval(), return_nodes={self.layer: 'features'}).eval().to(device)
        self.model.requires_grad_(False)
        with torch.inference_mode():
            example = torch.zeros((1, 3, self.input_size, self.input_size), device=device)
            features = self.model(example)['features']
        if features.ndim != 4:
            raise ValueError(f'Слой {self.layer!r} должен возвращать пространственную карту (N, C, H, W)')
        self.map_shape = tuple(features.shape[1:])
        self.dimension = self.map_shape[0]
        logging.info('%s, слой %s, вход %d×%d: карта признаков %s',
                     type(self).__name__, self.layer, self.input_size, self.input_size, self.map_shape)

    def detect_and_compute(self, image):
        """Преобразует карту признаков CNN в набор локальных дескрипторов."""
        from PIL import Image
        with self.torch.inference_mode():
            tensor = self.transform(Image.fromarray(image)).unsqueeze(0).to(self.device)
            features = self.model(tensor)['features'][0]
            return features.permute(1, 2, 0).reshape(-1, features.shape[0]).cpu().numpy().copy()


class ResNetExtractor(CnnExtractorBase):
    """Извлекает признаки из последнего свёрточного блока ResNet18."""

    default_layer = 'layer4'

    def architecture(self):
        """Возвращает архитектуру и веса ResNet18."""
        from torchvision.models import resnet18, ResNet18_Weights
        return resnet18, ResNet18_Weights.IMAGENET1K_V1


class MobileNetExtractor(CnnExtractorBase):
    """Извлекает признаки из блока features[17] сети MobileNetV2."""

    default_layer = 'features.17'

    def architecture(self):
        """Возвращает архитектуру и веса MobileNetV2."""
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        return mobilenet_v2, MobileNet_V2_Weights.IMAGENET1K_V1
