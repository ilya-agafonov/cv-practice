from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
WEIGHTS = {
    "yolov5n": (
        "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx",
        "04f0e55c26f58d17145b36045780fe1250d5bd2187543e11568e5141d05b3262",
    ),
    "yolox_tiny": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    "nanodet": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx",
        "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
    ),
}


def get_weights(model: str) -> Path:
    """Download a missing checkpoint and publish it only after verification."""
    url, expected = WEIGHTS[model]
    path = MODEL_DIR / f"{model}.onnx"
    if path.is_file():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {path}. Check the file or specify --weights.")
        return path

    logging.info("Downloading %s from %s", model, url)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Incorrect SHA-256 for {url}")
    with TemporaryDirectory(dir=MODEL_DIR) as directory:
        temporary = Path(directory) / path.name
        temporary.write_bytes(data)
        temporary.replace(path)
    return path
