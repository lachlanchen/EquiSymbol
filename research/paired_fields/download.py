"""Verify the attributed SROIE release. Downloads only, no image or entity reads."""

from hashlib import sha256
from pathlib import Path
import tempfile

import requests

REPO = "jsdnrs/ICDAR2019-SROIE"
VERSION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{VERSION}"
FOLDER = Path.home() / ".cache/equisymbol/sroie" / VERSION
PINS = {
    "train": (
        318620215,
        "b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887",
    ),
    "test": (
        191045976,
        "04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2",
    ),
}


def check(path, key):
    n, h = PINS[key]
    if path.stat().st_size != n:
        raise ValueError(f"Bad SROIE size {key}")
    d = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    if d.hexdigest() != h:
        raise ValueError(f"Bad SROIE hash {key}")
    return path


def corpus(key, *, fetch=False):
    n, _ = PINS[key]
    dst = FOLDER / f"{key}-00000-of-00001.parquet"
    if not dst.exists() and fetch:
        dst.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as work:
            p = Path(work) / dst.name
            with requests.get(
                f"{BASE}/data/{dst.name}", stream=True, timeout=(15, 60)
            ) as response, p.open("xb") as f:
                if response.status_code != 200:
                    raise OSError(f"SROIE {key} returned {response.status_code}")
                for b in response.iter_content(1 << 20):
                    if f.tell() + len(b) > n:
                        raise ValueError("Oversized source")
                    f.write(b)
            check(p, key)
            dst.hardlink_to(p)
    return check(dst, key)


if __name__ == "__main__":
    for k in PINS:
        print(k, corpus(k, fetch=True).stat().st_size, PINS[k][1], flush=True)
