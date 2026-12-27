#нейросети
from abc import abstractmethod
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image as PilImage
from torch import Tensor, nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from torchvision.models import ( #библиотека, где лежат готовые архит-ры нейросетей
    MobileNet_V3_Large_Weights,
    WeightsEnum,
    mobilenet_v3_large,
    EfficientNet_B0_Weights,
    efficientnet_b0,
)
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names

from cv_practice.images import Image

from .base import DescriptorMatrix, FeatureExtractor
#папка, куда скачиваются все веса
CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "checkpoints"


def _pretrained_state(weights: WeightsEnum) -> dict[str, Tensor]:
    try:
        return weights.get_state_dict(
            model_dir=str(CHECKPOINTS_DIR),
            map_location="cpu",
            check_hash=True,
            weights_only=True,
        )
    except OSError as error:
        raise RuntimeError(
            f"Не удалось получить веса. Загрузите {weights.url} "
            f"в папку {CHECKPOINTS_DIR}. Причина — {error}"
        ) from error


#класс содержит то, что одинаково для всех нейросетей
class CnnExtractorBase(FeatureExtractor):
    default_layer: str
    #Инициализация (Создание сети)
    @threadpool_limits.wrap(limits=4)
    def __init__(self, *, device: str = "cpu", layer: str | None = None) -> None:
        if device == "auto": #проверяется на чем считать     
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна, выберите --device cpu.")
        self.device = torch.device(device)
        model, self.preprocess = self._load_backbone()
        self.layer = layer if layer is not None else self.default_layer   #передаем имя слоя 
        model.eval()
        _, nodes = get_graph_node_names(model) 
        if not self.layer or not any(
            node == self.layer or node.startswith(self.layer + ".") for node in nodes
        ):
            raise ValueError(
                f"Неизвестный слой {self.layer!r} для {self.name}. "
                f"Список узлов: list_layers({self.name!r}) из этого модуля."
            )
        self.backbone = create_feature_extractor(model, return_nodes={self.layer: "activation"}).to(self.device).eval().requires_grad_(False) #!
        # пробный запуск
        with torch.inference_mode():
            probe = self.preprocess(PilImage.new("RGB", (256, 256)))
            activation = self.backbone(probe.unsqueeze(0).to(self.device))["activation"]
            self._check_activation(activation)
            self.descriptor_size = int(activation.shape[1]) #сколько чисел в одном дискр

    @staticmethod
    def _check_activation(activation: Tensor) -> None: #выход слоя подход форму
        if not isinstance(activation, Tensor) or activation.ndim not in (2, 4):
            raise ValueError("Выберите слой с выходом [N, C, H, W] или [N, C].")

    @abstractmethod
    def _load_backbone(self) -> tuple[nn.Module, nn.Module]:
        """Загружает обученный backbone и преобразование его входа."""

    #обр-ка настоящей фотогр
    @torch.inference_mode() #режим «только предсказание». Он отключает автоматич дифференцирование. 
    def detect_and_compute(self, image: Image) -> DescriptorMatrix:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #картинка в RGB, масшт-ся и нормир-ся
        tensor: Tensor = self.preprocess(PilImage.fromarray(rgb))
        activation = self.backbone(tensor.unsqueeze(0).to(self.device))["activation"]
        self._check_activation(activation)
        # Каждая позиция карты признаков даёт один локальный дескриптор.
        descriptors = (
            activation[0].permute(1, 2, 0).reshape(-1, self.descriptor_size)
            if activation.ndim == 4 else activation
        )
        return F.normalize(descriptors, p=2, dim=1).cpu().numpy()


class MobileNetV3LargeExtractor(CnnExtractorBase):
    name = "mobilenet_v3_large"
    default_layer = "features.16"

    def _load_backbone(self) -> tuple[nn.Module, nn.Module]:
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = mobilenet_v3_large(weights=None)
        model.load_state_dict(_pretrained_state(weights))
        return model, weights.transforms()


class FullImagePreprocess(nn.Module):   # Свой модуль предобработки для EfficientNet
    """Сохраняет всё здание: масштабирование с сохранением пропорций без обрезки."""
    def forward(self, image: PilImage.Image) -> Tensor:
        rgb = np.asarray(image)
        height, width = rgb.shape[:2]
        scale = 288 / min(height, width)
        rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 255.0 #пиксели в тензор 
        mean = torch.tensor([.485, .456, .406])[:, None, None]
        std = torch.tensor([.229, .224, .225])[:, None, None]
        return (tensor - mean) / std


class EfficientNetB0Extractor(CnnExtractorBase):
    name = "efficientnet_b0"
    default_layer = "features.8"

    def _load_backbone(self) -> tuple[nn.Module, nn.Module]:
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=None)
        model.load_state_dict(_pretrained_state(weights))
        return model, FullImagePreprocess()


def list_layers(name: str) -> list[str]:
    """Узлы графа в режиме eval; веса и датасет не нужны."""
    factories = {"mobilenet_v3_large": mobilenet_v3_large, "efficientnet_b0": efficientnet_b0}
    _, nodes = get_graph_node_names(factories[name](weights=None).eval())
    return nodes

