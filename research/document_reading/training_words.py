"""Read training transcriptions only for pages named in the original training list."""

from pathlib import Path
import json
import os
from . import archives as a

PROTOCOL = "17101e32ee2977fb08a43fc2141a0b7cce99cbb9dc1bfd3219ae3e2b62792f29"
RULE = "f66253b380cb6f5643db7411babfdb17df1712d1e23364fb9336a56ff609adb5"
REVISION = "95bfa56a06adffcd4175a15195491ae3c381fde9"
ROOT = "https://huggingface.co/datasets/gamusa/docvqa-task1-spdocvqa/resolve/" + REVISION + "/"
INDEX = "annotations/train_v1.0_withQT.json"
OCR = "ocr/spdocvqa_ocr.tar.gz"
FILES = {
    INDEX: dict(
        size=11565103, sha256="43387cf83475e60577c0081336b410f39d29dfc454320ded0f85e5c93a9e6436"
    ),
    OCR: dict(size=62947099, sha256="a7bff42f316f7576e9c17afaeb7220df332757367f9c019e937b76459354fabe"),
}
FOLDER = a.PRIVATE / "data" / "geometry"


def get(key, *, obtain=False):
    if (
        not __debug__
        or a.checksum(a.PUBLIC / "protocol.md") != PROTOCOL
        or a.checksum(a.PUBLIC / "word-geometry.md") != RULE
    ):
        raise ValueError("Verify training access policy")
    spec = FILES[key]
    path = FOLDER / Path(key).name
    if obtain:
        a.obtain(path, ROOT + key, spec, rate=4)
    if not a.valid(path, spec):
        raise ValueError("Authenticate original training data")
    return path


def source():
    doc = json.loads(get(INDEX).read_bytes())
    if doc["dataset_split"] != "train" or not doc["data"]:
        raise ValueError("Only official training records are permitted")
    return doc["data"]


if __name__ == "__main__":
    os.umask(0o077)
    for k in FILES:
        print(k, get(k, obtain=True).stat().st_size, flush=True)
