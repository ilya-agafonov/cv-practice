"""Однократная загрузка трёх ONNX-моделей для входа 640 × 480."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


MODEL_DIR = Path(__file__).resolve().parent / "models"
SOURCES = {
    "yolov8n": (
        "https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n.onnx",
        "fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a",
    ),
    "yolov9t": (
        "https://dl.opencv.org/models/yolov9/yolov9t.onnx",
        "f96f3e809a8861616f102add785a0fdb6d7973dfa542a577eb4c56683f341be7",
    ),
    "yolo11n": (
        "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx",
        "baeb4c1d6f3bb460689823cc2d40daa31e6156f2517fcd48aab0db9490d9f4e5",
    ),
}


def download_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (url, checksum) in SOURCES.items():
        path = MODEL_DIR / f"{name}.onnx"
        if path.exists() and sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        print(f"Загрузка {name}...")
        with urlopen(url, timeout=30) as response:
            data = response.read()
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f"Контрольная сумма {name} не совпала")
        path.write_bytes(data)
    print("Все три модели готовы")


if __name__ == "__main__":
    download_models()
