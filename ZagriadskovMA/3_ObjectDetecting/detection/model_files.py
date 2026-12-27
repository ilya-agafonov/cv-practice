"""Загрузка конфигураций и обученных сетей, используемых OpenCV DNN."""
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

MODELS = Path(__file__).resolve().parents[1] / "models"
YOLO_SHA256 = "523e4e69e1d015393a1b0a441cef1d9c7659e3eb2d7e15f793f060a21b32f297"
TF_MODELS = {
    "ssd300": "ssd_mobilenet_v1_coco_2017_11_17",
    "faster-rcnn": "faster_rcnn_inception_v2_coco_2018_01_28",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, destination, member=None, expected_hash=None):
    if destination.is_file() and (not expected_hash or sha256(destination) == expected_hash):
        return
    with TemporaryDirectory(dir=MODELS) as tmp:
        archive = Path(tmp) / "download"
        print(f"Downloading {destination.name}", flush=True)
        request = Request(url, headers={"User-Agent": "cv-practice/1.0"})
        with urlopen(request, timeout=90) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        if expected_hash and sha256(archive) != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {destination.name}")
        if member:
            extracted = Path(tmp) / "graph.pb"
            with tarfile.open(archive) as tar, tar.extractfile(member) as src:
                with extracted.open("wb") as file:
                    shutil.copyfileobj(src, file)
            archive = extracted
        archive.replace(destination)


def model_files(name):
    MODELS.mkdir(exist_ok=True)
    if name == "yolov3":
        weights, config = MODELS / "yolov3.weights", MODELS / "yolov3.cfg"
        fetch("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg", config)
        try:
            fetch("https://data.pjreddie.com/files/yolov3.weights", weights, expected_hash=YOLO_SHA256)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, ValueError) as error:
            print(f"{error}. Trying the Darknet GitHub mirror.", flush=True)
            fetch("https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov3.weights",
                  weights, expected_hash=YOLO_SHA256)
    else:
        stem = TF_MODELS[name]
        weights, config = MODELS / f"{stem}.pb", MODELS / f"{stem}.pbtxt"
        fetch(f"https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/dnn/{stem}.pbtxt", config)
        fetch(f"https://storage.googleapis.com/download.tensorflow.org/models/object_detection/{stem}.tar.gz",
              weights, f"{stem}/frozen_inference_graph.pb")
    return weights, config
