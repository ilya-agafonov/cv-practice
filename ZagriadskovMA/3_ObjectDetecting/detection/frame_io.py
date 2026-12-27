from contextlib import contextmanager
import cv2

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@contextmanager
def frames(path, stride, require_ids=False):
    if path.is_dir() or path.suffix.lower() in IMAGE_TYPES:
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES) if path.is_dir() else [path]

        def images():
            for i in range(0, len(paths), stride):
                p = paths[i]
                if require_ids and not p.stem.isdigit():
                    raise ValueError(f"Expected numeric frame name: {p}")
                frame = cv2.imread(str(p))
                if frame is None:
                    raise ValueError(f"Cannot read {p}")
                yield int(p.stem) if p.stem.isdigit() else i, frame

        yield images(), 30.0 / stride
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")

        def video():
            index = 0
            while cap.grab():
                if index % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {index}")
                    yield index, frame
                index += 1

        try:
            yield video(), (cap.get(cv2.CAP_PROP_FPS) or 30) / stride
        finally:
            cap.release()


class FrameWriter:
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.video = None

    def write(self, index, frame):
        path = self.path
        if path.suffix.lower() in {".avi", ".mp4"}:
            if self.video is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                codec = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
                self.video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                                             self.fps, frame.shape[1::-1])
                if not self.video.isOpened():
                    raise ValueError(f"Cannot write {path}")
            self.video.write(frame)
        else:
            path.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path / f"{index:06}.jpg"), frame):
                raise OSError(f"Cannot save frame {index}")

    def release(self):
        if self.video is not None:
            self.video.release()
