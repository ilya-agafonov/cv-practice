"""Download the official DINOv2 ViT-S/14 checkpoint to the lab directory."""

from hashlib import sha256
from pathlib import Path

DINOV2_CHECKPOINT = Path(__file__).resolve().parent / "weights" / "dinov2_vits14_pretrain.pth"
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
DINOV2_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def matches_checksum(path):
    if not path.is_file():
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == DINOV2_SHA256


def main():
    if matches_checksum(DINOV2_CHECKPOINT):
        print(f"Checkpoint already available: {DINOV2_CHECKPOINT}")
        return

    from torch.hub import download_url_to_file, get_dir

    cached_path = Path(get_dir()).resolve() / "checkpoints" / DINOV2_CHECKPOINT.name
    source = cached_path.as_uri() if matches_checksum(cached_path) else DINOV2_URL
    DINOV2_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    download_url_to_file(source, str(DINOV2_CHECKPOINT), hash_prefix=DINOV2_SHA256)
    print(f"Checkpoint saved: {DINOV2_CHECKPOINT}")


if __name__ == "__main__":
    main()
