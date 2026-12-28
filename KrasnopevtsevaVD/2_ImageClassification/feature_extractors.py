from __future__ import annotations

import inspect
from abc import ABC, abstractmethod

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.feature_extraction import create_feature_extractor



class FeatureExtractor(ABC):

    descriptor_size: int
    _registry: dict[str, type["FeatureExtractor"]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        name = cls.name()
        if not isinstance(name, str) or not name:
            return
        FeatureExtractor._registry[name] = cls


    #вход  — BGR-изображение (H, W, 3), np.uint8
    #выход — descriptors: (N, d) float32
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def get_params(self) -> dict:
        ...

    @classmethod
    @abstractmethod
    def name(cls) -> str:
        ...

    @classmethod
    def create(cls, name: str, **params) -> "FeatureExtractor":
        key = name.lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise ValueError(f"Неизвестный экстрактор {name!r}. Доступны: {available}")
        return cls._registry[key](**params)

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)




class ClassicalExtractor(FeatureExtractor, ABC):
    # grayscale + resize по длинной стороне

    def __init__(self, max_side: int = 800, nfeatures: int = 1000):
        self.max_side = int(max_side)
        self.nfeatures = int(nfeatures)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        long_side = max(h, w)
        if long_side > self.max_side:
            scale = self.max_side / long_side
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return gray

    def get_params(self) -> dict:
        return {"max_side": self.max_side, "nfeatures": self.nfeatures}


class SiftExtractor(ClassicalExtractor):
    #SIFT + опциональный RootSIFT (L1 + sqrt).

    def __init__(self, max_side: int = 800, nfeatures: int = 1000, use_rootsift: bool = True):
        super().__init__(max_side=max_side, nfeatures=nfeatures)
        self.use_rootsift = bool(use_rootsift)
        self.descriptor_size = 128
        self._sift = cv2.SIFT_create(nfeatures=self.nfeatures)

    @classmethod
    def name(cls) -> str:
        return "sift"

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = self.preprocess(image)
        kps, desc = self._sift.detectAndCompute(gray, None)

        if desc is None or len(kps) == 0:
            return np.zeros((0, self.descriptor_size), np.float32)

        desc = desc.astype(np.float32)

        if self.use_rootsift:
            desc /= (desc.sum(axis=1, keepdims=True) + 1e-7)
            desc = np.sqrt(desc)

        return desc

    def get_params(self) -> dict:
        params = super().get_params()
        params["use_rootsift"] = self.use_rootsift
        return params


class OrbExtractor(ClassicalExtractor):
    #ORB с распаковкой бинарного дескриптора в 256 float 0/1

    def __init__(self, max_side: int = 800, nfeatures: int = 1000, fast_threshold: int = 10):
        super().__init__(max_side=max_side, nfeatures=nfeatures)
        self.fast_threshold = int(fast_threshold)
        self.descriptor_size = 256
        self._orb = cv2.ORB_create(
            nfeatures=self.nfeatures,
            fastThreshold=self.fast_threshold,
        )

    @classmethod
    def name(cls) -> str:
        return "orb"

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = self.preprocess(image)
        kps, desc = self._orb.detectAndCompute(gray, None)

        if desc is None or len(kps) == 0:
            return np.zeros((0, self.descriptor_size), np.float32)

        # desc: (N, 32) uint8 -> (N, 256) float32 0/1
        return np.unpackbits(desc, axis=1).astype(np.float32)

    def get_params(self) -> dict:
        params = super().get_params()
        params["fast_threshold"] = self.fast_threshold
        return params



class CnnExtractorBase(FeatureExtractor, ABC):

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        layer: str | None = None,
        input_size: int = 224,
        device: str = "cuda",
        l2_normalize: bool = True,
    ):
        self.layer = layer or self.default_layer()
        self.input_size = int(input_size)
        self.l2_normalize = bool(l2_normalize)
        self.device = self._resolve_device(device)

        self.model = self.build_model().to(self.device).eval()
        self.extractor = create_feature_extractor(
            self.model, return_nodes={self.layer: "feat"}
        )

        self.descriptor_size = self._infer_descriptor_size()

    @classmethod
    @abstractmethod
    def default_layer(cls) -> str:
        ...

    @abstractmethod
    def build_model(self) -> torch.nn.Module:
        ...

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            print("[warn] CUDA недоступна, используется CPU")
            device = "cpu"
        return torch.device(device)

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )
        x = resized.astype(np.float32) / 255.0
        x = (x - self.IMAGENET_MEAN) / self.IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(x).unsqueeze(0).to(self.device)  # 1CHW

    def _infer_descriptor_size(self) -> int:
        dummy = torch.zeros(
            1, 3, self.input_size, self.input_size, device=self.device
        )
        with torch.no_grad():
            feat = self.extractor(dummy)["feat"]
        if feat.ndim != 4:
            raise ValueError(
                f"Слой {self.layer!r} вернул тензор формы {tuple(feat.shape)}, "
                f"ожидается NCHW"
            )
        return int(feat.shape[1])

    def postprocess(self, feat: torch.Tensor) -> np.ndarray:
        #  1 x C x H x W -> (H*W) x C
        feat = feat.squeeze(0)  # C x H x W
        c, h, w = feat.shape
        arr = feat.permute(1, 2, 0).reshape(h * w, c)
        arr = arr.detach().cpu().numpy().astype(np.float32)
        if self.l2_normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return arr

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        x = self.preprocess(image)
        with torch.no_grad():
            feat = self.extractor(x)["feat"]
        return self.postprocess(feat)

    def get_params(self) -> dict:
        return {
            "layer": self.layer,
            "input_size": self.input_size,
            "device": str(self.device),
            "l2_normalize": self.l2_normalize,
        }


class AlexNetExtractor(CnnExtractorBase):
    #AlexNet, слой features.11 (conv5 + ReLU): 1x256x13x13 -> 169x256 при входе 224.

    def __init__(
        self,
        layer: str | None = None,
        input_size: int = 224,
        device: str = "cuda",
        l2_normalize: bool = True,
    ):
        super().__init__(
            layer=layer,
            input_size=input_size,
            device=device,
            l2_normalize=l2_normalize,
        )

    @classmethod
    def name(cls) -> str:
        return "alexnet"

    @classmethod
    def default_layer(cls) -> str:
        return "features.11"

    def build_model(self):
        return torchvision.models.alexnet(
            weights=torchvision.models.AlexNet_Weights.IMAGENET1K_V1
        )


class ResNet101Extractor(CnnExtractorBase):
    #ResNet-101, слой layer3: 1x1024x14x14 -> 196x1024 при входе 224

    def __init__(
        self,
        layer: str | None = None,
        input_size: int = 224,
        device: str = "cuda",
        l2_normalize: bool = True,
    ):
        super().__init__(
            layer=layer,
            input_size=input_size,
            device=device,
            l2_normalize=l2_normalize,
        )

    @classmethod
    def name(cls) -> str:
        return "resnet101"

    @classmethod
    def default_layer(cls) -> str:
        return "layer3"

    def build_model(self):
        return torchvision.models.resnet101(
            weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V2
        )