"""Download the two public evaluation sources, never a model or training corpus."""

from hashlib import sha1, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
from urllib.request import urlopen

CACHE = Path.home() / ".cache/equisymbol/ink-translation"
CHECK = {
    "en-zh_CN.jsonl": (
        "wmt24pp",
        "fd7405c06494bc66a57b25f55d217a72f96e60dc",
        "en-zh_CN.jsonl",
        1061605,
        "f3b9e41a187cca4490955223b0e028de80405b60",
    ),
    "pages.parquet": (
        "wmt24pp-images",
        "866bc22e7a0ceaa7bf347a45beef4bbf05d9c464",
        "data/test-00000-of-00001.parquet",
        151418684,
        "7ac22d5347bcb8810f89ca8b5833cc3ac580745658a4a4918e6138a75422cc4c",
    ),
}


def verify(path, visible):
    *_, n, label = CHECK[visible]
    assert path.stat().st_size == n
    h = sha1(f"blob {n}\0".encode())
    a = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
            a.update(buf)
    if label not in (h.hexdigest(), a.hexdigest()):
        raise ValueError(visible)
    return a.hexdigest()


def fetch(visible):
    family, pin, k, _, _ = CHECK[visible]
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = CACHE / visible
    if not target.exists():
        url = f"https://huggingface.co/datasets/google/{family}/resolve/{pin}/{k}"
        with NamedTemporaryFile(dir=CACHE) as tempfile, urlopen(url, timeout=60) as src:
            for buf in iter(lambda: src.read(1 << 20), b""):
                tempfile.write(buf)
            tempfile.flush()
            verify(Path(tempfile.name), visible)
            os.link(tempfile.name, target)
    print(visible, verify(target, visible), flush=True)


if __name__ == "__main__":
    for name in CHECK:
        fetch(name)
