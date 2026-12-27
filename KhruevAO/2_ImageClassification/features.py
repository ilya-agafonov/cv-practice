"""Extract local OpenCV descriptors or local descriptors from pretrained vision backbones."""

from abc import ABC, abstractmethod
from itertools import islice

import cv2
import numpy as np

from data import read_image
from download_dinov2_weights import DINOV2_CHECKPOINT

METHODS = ("sift", "orb", "resnet18", "mobilenet_v3_small", "dinov2_vits14")


class FeatureExtractor(ABC):
    @staticmethod
    def create(method, device="auto", batch_size=32, layer=None):
        if layer is not None and method in ("sift", "orb"):
            raise ValueError("--layer requires a neural feature extractor.")
        if method in ("sift", "orb"):
            return ClassicalExtractor(method)
        if method == "dinov2_vits14":
            return DinoExtractor(device, batch_size, layer)
        return CnnExtractorBase(method, device, batch_size, layer)

    @abstractmethod
    def detect_and_compute(self, paths):
        """Yield one float32 descriptor matrix per image, in input order."""


def normalize_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class ClassicalExtractor(FeatureExtractor):
    def __init__(self, method):
        self.method = method
        cv2.setNumThreads(2)
        self.detector = (cv2.SIFT_create(nfeatures=400) if method == "sift"
                         else cv2.ORB_create(nfeatures=400))
        self.dimension = 128 if method == "sift" else 256

    def detect_and_compute(self, paths):
        for path in paths:
            image = read_image(path)
            from PIL import Image
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            _, descriptors = self.detector.detectAndCompute(gray, None)
            if descriptors is None:
                yield np.empty((0, self.dimension), dtype=np.float32)
            elif self.method == "orb":
                # Squared Euclidean distance between unpacked binary descriptors is Hamming distance.
                yield np.unpackbits(descriptors, axis=1).astype(np.float32)
            else:
                yield normalize_rows(descriptors)


class TorchExtractor(FeatureExtractor):
    def __init__(self, device, batch_size):
        import torch

        self.torch = torch
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        self.batch_size = batch_size

    def detect_and_compute(self, paths):
        iterator = iter(paths)
        torch = self.torch
        while batch := list(islice(iterator, self.batch_size)):
            tensor = torch.stack([self.preprocess(read_image(path)) for path in batch]).to(self.device)
            with torch.inference_mode():
                descriptors = self.encode(tensor)
                matrices = torch.nn.functional.normalize(descriptors.float(), dim=-1).cpu().numpy()
            yield from matrices

    @abstractmethod
    def encode(self, tensor):
        """Return a batch with shape (images, locations, channels)."""


class CnnExtractorBase(TorchExtractor):
    def __init__(self, method, device, batch_size, layer=None):
        from torchvision import models
        from torchvision.models.feature_extraction import create_feature_extractor

        super().__init__(device, batch_size)
        if method == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            model = models.resnet18(weights=weights)
            default_layer = "layer4"
        elif method == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            model = models.mobilenet_v3_small(weights=weights)
            default_layer = "features"
        else:
            raise ValueError(f"Unknown feature method: {method}")
        self.layer = default_layer if layer is None else layer
        self.preprocess = weights.transforms()
        try:
            self.features = create_feature_extractor(
                model.eval(), return_nodes={self.layer: "features"}
            ).to(self.device).eval()
        except ValueError as error:
            raise ValueError(f"Cannot select layer {self.layer!r} in {method}: {error}") from error

    def encode(self, tensor):
        activation = self.features(tensor)["features"]
        if self.torch.is_tensor(activation) and activation.shape[:1] == tensor.shape[:1]:
            if activation.ndim == 4:
                return activation.flatten(2).transpose(1, 2)
            if activation.ndim == 2:
                return activation.unsqueeze(1)
        shape = getattr(activation, "shape", type(activation).__name__)
        raise ValueError(f"Layer {self.layer!r} returned {shape}. Expected [B, C, H, W] or [B, C].")


class DinoExtractor(TorchExtractor):
    def __init__(self, device, batch_size, layer=None):
        from torchvision import transforms

        super().__init__(device, batch_size)
        self.preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        use_local_checkpoint = DINOV2_CHECKPOINT.is_file()
        model = self.torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14",
            trust_repo=True, pretrained=not use_local_checkpoint,
        )
        self.block_index = None
        if layer is not None:
            prefix, _, index = layer.partition(".")
            if prefix != "blocks" or not index.isdecimal() or int(index) >= model.n_blocks:
                raise ValueError(f"DINOv2 layer must be blocks.0 through blocks.{model.n_blocks - 1}.")
            self.block_index = int(index)
        if use_local_checkpoint:
            state_dict = self.torch.load(DINOV2_CHECKPOINT, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
        self.model = model.to(self.device).eval()

    def encode(self, tensor):
        if self.block_index is None:
            return self.model.forward_features(tensor)["x_norm_patchtokens"]
        (patch_tokens,) = self.model.get_intermediate_layers(tensor, n=[self.block_index])
        return patch_tokens
