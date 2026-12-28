import os
from abc import ABC, abstractmethod
import cv2
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
VIDEO_EXTENSIONS = (".mp4", ".avi")


class FrameWriter(ABC):

    @abstractmethod
    def write(self, frame: np.ndarray, frame_index: int = 0) -> None:
        pass

    def release(self) -> None:
        pass

    @classmethod
    def create(
        cls,
        path_to_output: str,
        fps: float = 25.0,
        extension: str = ".jpg",
    ) -> "FrameWriter":
        lower_path = path_to_output.lower()
        if lower_path.endswith(VIDEO_EXTENSIONS):
            return VideoWriter(path_to_output, fps=fps)
        if lower_path.endswith(IMAGE_EXTENSIONS):
            return ImageWriter(path_to_output)
        return ImageSequenceWriter(path_to_output, extension=extension)


class ImageWriter(FrameWriter):

    def __init__(self, path_to_output: str) -> None:
        if not path_to_output.lower().endswith(IMAGE_EXTENSIONS):
            raise ValueError(
                f"Неподдерживаемый формат файла: {path_to_output}. "
                f"Допустимые расширения: {IMAGE_EXTENSIONS}"
            )
        self.path_to_output = path_to_output

    def write(self, frame: np.ndarray, frame_index: int = 0) -> None:
        parent_dir = os.path.dirname(self.path_to_output)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        ok = cv2.imwrite(self.path_to_output, frame)
        if not ok:
            raise IOError(f"Не удалось сохранить изображение: {self.path_to_output}")


class ImageSequenceWriter(FrameWriter):

    def __init__(self, path_to_output: str, extension: str = ".jpg") -> None:
        if not extension.startswith("."):
            extension = "." + extension
        if not extension.lower().endswith(IMAGE_EXTENSIONS):
            raise ValueError(
                f"Неподдерживаемое расширение: {extension}. "
                f"Допустимые расширения: {IMAGE_EXTENSIONS}"
            )
        self.path_to_output = path_to_output
        self.extension = extension
        os.makedirs(self.path_to_output, exist_ok=True)

    def write(self, frame: np.ndarray, frame_index: int = 0) -> None:
        filename = f"frame_{frame_index:06d}{self.extension}"
        filepath = os.path.join(self.path_to_output, filename)

        ok = cv2.imwrite(filepath, frame)
        if not ok:
            raise IOError(f"Не удалось сохранить кадр: {filepath}")


class VideoWriter(FrameWriter):

    def __init__(self, path_to_output: str, fps: float = 25.0) -> None:
        if not path_to_output.lower().endswith(VIDEO_EXTENSIONS):
            raise ValueError(
                f"Неподдерживаемый формат видео: {path_to_output}. "
                f"Допустимые расширения: {VIDEO_EXTENSIONS}"
            )
        self.path_to_output = path_to_output
        self.fps = fps if fps and fps > 0 else 25.0
        self.writer = None

    def write(self, frame: np.ndarray, frame_index: int = 0) -> None:
        if self.writer is None:
            parent_dir = os.path.dirname(self.path_to_output)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

            codec = "mp4v" if self.path_to_output.lower().endswith(".mp4") else "XVID"
            fourcc = cv2.VideoWriter_fourcc(*codec)
            height, width = frame.shape[:2]

            self.writer = cv2.VideoWriter(
                self.path_to_output, fourcc, self.fps, (width, height)
            )
            if not self.writer.isOpened():
                self.writer = None
                raise IOError(f"Не удалось создать видеофайл: {self.path_to_output}")

        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None