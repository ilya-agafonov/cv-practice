"""Подготовить локальную копию дорожной последовательности MOV03478."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "dataset"
NAME = "car_detection_dataset"
URL = "https://cloud.unn.ru/s/bQedkcPmyMcKT63/download"


def ready(folder):
    return ((folder / "mov03478_bboxes.txt").is_file()
            and any((folder / "imgs_MOV03478").glob("*.jpg")))


def main():
    ROOT.mkdir(exist_ok=True)
    target = ROOT / NAME
    if ready(target):
        print(f"Данные уже доступны: {target}")
        return
    archive = ROOT / f"{NAME}.zip"
    with TemporaryDirectory(dir=ROOT) as temp:
        work = Path(temp)
        candidate = archive
        if not archive.exists():
            candidate = work / "download.zip"
            with urlopen(URL, timeout=60) as response, candidate.open("wb") as file:
                shutil.copyfileobj(response, file)
        with ZipFile(candidate) as zipped:
            zipped.extractall(work / "unpacked")
        folders = [p.parent for p in (work / "unpacked").rglob("mov03478_bboxes.txt")
                   if ready(p.parent)]
        if len(folders) != 1:
            raise ValueError("В архиве ожидался один каталог с кадрами и разметкой")
        if candidate != archive:
            candidate.replace(archive)
        if target.exists():
            shutil.copytree(folders[0], target, dirs_exist_ok=True)
        else:
            folders[0].rename(target)
    print(f"Датасет готов: {target}")


if __name__ == "__main__":
    main()
