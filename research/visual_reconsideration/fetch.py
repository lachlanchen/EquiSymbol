"""Fetch the publisher's three archives and verify the bytes. No label reads."""

import os
import shutil
from pathlib import Path
import requests

from research.visual_dialogue import common as c

A = Path("evidence/stream-v1/visual-reconsideration")
W = Path.home() / ".cache/equisymbol/visual-reconsideration"
REV = "c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b"
PLAN = "8788de94ba0cb0a105c2c15d876ccfac538240b283eddd6db7df5b45181f7370"
FILES = [
    [363481496, "a304e19f589020ba9eb402fa82c44bdb63636392a9f492c7c1b187813afd7876"],
    [395411154, "5c1cc5c6cd86d345bf8ef9c25a53048852f28aee64d96ba1cc5e6c2a7370895f"],
    [229711664, "7c895cf4219ec2ba62826cad4cb92eb7312f88490a582a7c5d076a449a1ff2c5"],
]


def paths():
    return {
        f"test-{i:05d}-of-00003.parquet": (size, digest)
        for i, (size, digest) in enumerate(FILES)
    }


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
            url = f"https://huggingface.co/datasets/ling99/OCRBench_v2/resolve/{REV}/data/{name}"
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
