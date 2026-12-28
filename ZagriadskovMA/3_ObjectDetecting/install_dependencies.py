"""Подготовить датасет и одну среду OpenCV DNN для CPU или CUDA."""
import argparse
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import venv

from detection.download_dataset import main as prepare_dataset

ROOT = Path(__file__).resolve().parent
ASSET_API = "https://api.github.com/repos/cudawarped/opencv-python-cuda-wheels/releases/assets/270762804"


def valid_wheel(path, checksum):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == checksum


def cuda_requirements(env, requirements):
    # Сохраняем исходную ссылку и SHA-256 в одном месте — requirements-cuda.txt.
    content = requirements.read_text(encoding="utf-8")
    entry = next(line for line in content.splitlines() if line.startswith("opencv-contrib-python @ "))
    url, checksum = entry.split(" @ ")[1].split("#sha256=")
    cache = env / "wheels"
    cache.mkdir(exist_ok=True)
    wheel = cache / url.rsplit("/", 1)[1]
    if not valid_wheel(wheel, checksum):
        headers = {"User-Agent": "cv-practice/1.0", "Accept": "application/octet-stream"}
        with TemporaryDirectory(dir=cache) as tmp:
            download = Path(tmp) / wheel.name
            for source in (url, ASSET_API):
                print(f"Downloading OpenCV from {source}", flush=True)
                try:
                    request = Request(source, headers=headers)
                    with urlopen(request, timeout=120) as response, download.open("wb") as file:
                        shutil.copyfileobj(response, file)
                except (OSError, HTTPException) as error:
                    print(error, flush=True)
                    continue
                if valid_wheel(download, checksum):
                    download.replace(wheel)
                    break
                print(f"Invalid download ({download.stat().st_size} bytes), SHA-256 mismatch.")
            else:
                raise SystemExit(f"Download {url} manually to {wheel} and retry --cuda.")
    local = env / "requirements-cuda-local.txt"
    local.write_text(content.replace(url, wheel.as_uri()), encoding="utf-8")
    return local


def install_environment(name, requirements):
    env = ROOT / name
    venv.EnvBuilder(with_pip=True).create(env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    dependencies = ROOT / requirements
    if name == ".venv-cuda":
        dependencies = cuda_requirements(env, dependencies)
    subprocess.run([str(python), "-m", "pip", "install", "--timeout", "120",
                    "-r", str(dependencies)], check=True)
    return python


def install_cuda():
    python = install_environment(".venv-cuda", "requirements-cuda.txt")
    site = python.parents[1] / "Lib" / "site-packages"
    # Windows ищет DLL расширений Python только в зарегистрированных каталогах.
    (site / "opencv_cuda_paths.py").write_text(
        """import os
from pathlib import Path

folders = list((Path(__file__).parent / "nvidia").glob("*/bin"))
handles = [os.add_dll_directory(str(folder)) for folder in folders]
os.environ["PATH"] = os.pathsep.join([*(str(p) for p in folders), os.environ["PATH"]])
""", encoding="utf-8")
    (site / "opencv_cuda_paths.pth").write_text("import opencv_cuda_paths\n", encoding="ascii")
    subprocess.run([str(python), "-c", """
import cv2
targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)
if cv2.dnn.DNN_TARGET_CUDA not in targets:
    raise SystemExit("OpenCV DNN CUDA unavailable. Check your NVIDIA GPU and driver.")
print("OpenCV", cv2.__version__, "DNN CUDA ready")
"""], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Выбрать .venv-cuda для Windows x64 (по умолчанию .venv)")
    args = parser.parse_args()
    if args.cuda and (sys.platform != "win32" or sys.maxsize <= 2**32):
        parser.error("--cuda requires Windows x64 and 64-bit Python")
    if args.cuda:
        install_cuda()
    else:
        install_environment(".venv", "requirements.txt")
    prepare_dataset()


if __name__ == "__main__":
    main()
