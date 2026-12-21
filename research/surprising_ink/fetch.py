"""Acquisition for academic evaluation. Never run code from the archive."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import sleep
from tempfile import NamedTemporaryFile

import requests

COMMIT = "5279eb90322806ea821cf922ad96a74b1fe761cf"
ROOT = "https://raw.githubusercontent.com/gingasan/lemon/" + COMMIT + "/"
GIT_ORIGINALS = {
    "README.md": [6858, "f0e230e929a57a083bf5adb521dfa5781c82bebb"],
    "confus/pinyin_sam.json": [760168, "0136e07a63384d5a97644b5136e60f6b173fdc5f"],
    "confus/pinyin_sim.json": [831009, "f9c025489ac8e6863799a0d15dcb6a97156e419c"],
    "confus/stroke.json": [664316, "9f0d8c8668b8b7f3583a6c884a4ba6a5c066a8d5"],
    "lemon_v2/car.txt": [1112974, "94b1b233d03f0b61f0ef19dafaee1ff013a33264"],
    "lemon_v2/cot.txt": [316046, "49e5f636419582043241cc34dffa9b6290b514ab"],
    "lemon_v2/enc.txt": [1033386, "f0af8e30b1e4a0b89839ad3458a44f4f1cd53d43"],
    "lemon_v2/gam.txt": [99544, "640263e6b97084f569f7ba540ba0f1f71ef2c434"],
    "lemon_v2/mec.txt": [633952, "7d651c1f286b4d3112a43d91b6a6e818ce093128"],
    "lemon_v2/new.txt": [1113874, "f2582910dd1dd4c02b165ba698a31a35e075c753"],
    "lemon_v2/nov.txt": [1666328, "099308d40aceaf9048e80ecb5c38d77a7621a540"],
    "run.py": [47546, "8c54d9cc0bb3f87390f622affee142bed086a84a"],
}
A = Path("evidence/stream-v1/surprising-ink")
P = Path("research/surprising_ink")
W = Path.home() / ".cache/equisymbol/surprising-ink"
PUBLIC = A / "edition.json"
PLAN = "538a9332b81dc95c9e6f3b1a10b91f9afb3c2c64c61249ae8cf5f4b60509c93f"
DOMAINS = tuple(
    k.split("/")[1].split(".")[0] for k in GIT_ORIGINALS if k.startswith("lemon_v2/")
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sealed(key, b):
    if key not in GIT_ORIGINALS:
        raise ValueError("Unexpected document")
    size, expected = GIT_ORIGINALS[key]
    if (
        len(b) != size
        or hashlib.sha1(
            f"blob {size}\0".encode() + b, usedforsecurity=False
        ).hexdigest()
        != expected
    ):
        raise ValueError("Wrong edition " + key)
    return dict(bytes=size, git_blob=expected, sha256=digest(b))


def archive(key):
    if key not in GIT_ORIGINALS:
        raise ValueError("Unexpected document")
    return W / "original" / key


def get(key):
    b = archive(key).read_bytes()
    sealed(key, b)
    return b


def obtain(session, key):
    path = archive(key)
    if path.is_file():
        return sealed(key, path.read_bytes())
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    for trial in range(4):
        try:
            response = session.get(ROOT + key, timeout=(8, 25))
            response.raise_for_status()
            body = response.content
            record = sealed(key, body)
            break
        except requests.RequestException:
            if trial == 3:
                raise
            sleep(2**trial)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(body)
    # Inert reference material, including a copy of the parser for verification.
    Path(tmp.name).replace(path)
    return record


def main():
    if digest((A / "protocol.md").read_bytes()) != PLAN:
        raise ValueError("Missing protocol")
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise ValueError("Restrict access")
    with requests.Session() as s:
        files = {key: obtain(s, key) for key in GIT_ORIGINALS}
    if "academic research" not in get("README.md").decode().lower():
        raise ValueError("Verify the terms")
    obj = dict(
        protocol=PLAN,
        commit=COMMIT,
        url=ROOT,
        files=files,
        domains=DOMAINS,
        academic_research_only=True,
        source=digest(Path(__file__).read_bytes()),
    )
    data = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
    if PUBLIC.exists():
        if PUBLIC.read_bytes() != data:
            raise ValueError("Existing receipt disagrees")
    else:
        with PUBLIC.open("xb") as f:
            f.write(data)
    print(digest(data), len(files), sum(r["bytes"] for r in files.values()))


if __name__ == "__main__":
    main()
