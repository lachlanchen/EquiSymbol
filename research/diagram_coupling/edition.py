"""Acquire and verify the AI2D files without opening rows or questions."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
from research.reading_field import fetch

ROOT = Path.home() / ".cache/equisymbol/diagram-coupling"
EDITION = Path("evidence/stream-v1/diagram-coupling") / "edition.json"
PIN = "cf790fa3d7afbef683f1d8840a10e54b5191c651932399ba690f5cedc3f641b1"


def source():
    data = EDITION.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Different diagram release")
    return json.loads(data)


def verified():
    for name, item in source()["files"].items():
        path = ROOT / name
        fetch.verify(path, item)
        yield path


def obtain():
    base = "https://huggingface.co/datasets/{source}/resolve/{revision}/".format(
        **source()
    )
    for name, item in source()["files"].items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            n = item["size"]
            with NamedTemporaryFile(dir=path.parent, delete=False) as fd:
                tmp = Path(fd.name)
                try:
                    for i in range(0, n, fetch.CHUNK):
                        fd.write(
                            fetch.readpart(base + name, i, min(i + fetch.CHUNK, n), n)
                        )
                    fd.flush()
                    os.fsync(fd.fileno())
                    fetch.verify(tmp, item)
                    os.link(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        fetch.verify(path, item)
        print(name, path.stat().st_size, item["sha256"], flush=True)


if __name__ == "__main__":
    obtain()
