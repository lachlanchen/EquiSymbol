"""Fetch the publisher's ten MTVQA shards and verify the bytes. No label reads."""

import os
import shutil
from pathlib import Path
import requests

from research.visual_dialogue import common as c

A = Path("evidence/stream-v1/question-contrast")
W = Path.home() / ".cache/equisymbol/question-contrast"
REV = "7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c"
PLAN = "e853ef37c9229919018f3a097bd42e2d7f9a565f11dcf514ca60350b15fa1b37"
FILES = {
    "test-00000-of-00003.parquet": [
        336398768,
        "5cfbb8df0cd49373196e01eeef74ecc2704f8df1f94e7e834500b6eeb34f3d2c"
    ],
    "test-00001-of-00003.parquet": [
        317022327,
        "43489994e340c3921f0120120367bf33042a44fdd4ce9198e34a8aa5875ca40f"
    ],
    "test-00002-of-00003.parquet": [
        356295187,
        "b66c6f8d0f0f62f60d4437d681abc2e4d99223fd7d7a1c94b449c553d6535162"
    ],
    "train-00000-of-00007.parquet": [
        420052682,
        "57b5e6a6aa586b5863aa844bac1f2c5089c3b1a6daa03cb6792c67bc88c12130"
    ],
    "train-00001-of-00007.parquet": [
        593806979,
        "6c531258d95ba09d863aa201c27d2dc8f90a69a6bc8f2f64b2a288b2743202e7"
    ],
    "train-00002-of-00007.parquet": [
        402497316,
        "210a15a863059c4eff518756b49d443467d33f19067d6d7e3d597fca1805940e"
    ],
    "train-00003-of-00007.parquet": [
        425524705,
        "327c102a3b5544aa8732a6eccf7ae956bccb64649b8e9f5af48343bfdf16ce31"
    ],
    "train-00004-of-00007.parquet": [
        403825875,
        "b838873bb0394ea14c430df14259ceba6cd3f7d00f89c6380b31edb845e9c550"
    ],
    "train-00005-of-00007.parquet": [
        517767748,
        "73d84488e8f999160bb3d5bd2bf3b0c51fe7bc3f3d7fb03043a42def7ad8fb5e"
    ],
    "train-00006-of-00007.parquet": [
        466501533,
        "c44373627e95fa9e0cc57d77bff208bb55581bdf5812c551d0518dc542b91e99"
    ]
}


def paths():
    return {k: tuple(v) for k,v in FILES.items()}


def authenticate():
    c.check(A / "protocol.md", PLAN)
    for name, (size, digest) in paths().items():
        source = W / name
        if source.stat().st_size != size:
            raise ValueError(name)
        c.check(source, digest)
    return W


def retrieve():
    os.umask(0o077)
    c.check(A / "protocol.md", PLAN)
    W.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in paths().items():
        path = W / name
        if path.exists():
            c.check(path, digest)
            continue
        if shutil.disk_usage(W).free < 2**34:
            raise RuntimeError("Insufficient working space")
        part = W / (name + ".part")
        offset = part.stat().st_size if part.exists() else 0
        if offset < size:
            url = f"https://huggingface.co/datasets/ByteDance/MTVQA/resolve/{REV}/data/{name}"
            header = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, stream=True, timeout=(30, 120), headers=header) as r:
                if r.status_code != (206 if offset else 200):
                    raise ValueError(name, r.status_code)
                if (
                    offset
                    and r.headers.get("Content-Range", "")
                    != f"bytes {offset}-{size-1}/{size}"
                ):
                    raise ValueError("Unexpected range")
                with part.open("ab" if offset else "xb") as h:
                    for block in r.iter_content(1 << 20):
                        if h.tell() + len(block) > size:
                            raise ValueError("Unexpected size")
                        h.write(block)
                    h.flush()
                    os.fsync(h.fileno())
        c.check(part, digest)
        os.link(part, path)
        part.unlink()
        print(name, digest, flush=True)
    authenticate()


if __name__ == "__main__":
    retrieve()
