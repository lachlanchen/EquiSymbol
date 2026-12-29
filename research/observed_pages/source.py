"""Fetch one immutable public evaluation release locally without loading any answers."""

from pathlib import Path
import os
from hashlib import sha256
import tempfile
import requests

REVISION = "c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b"
SOURCE = "https://huggingface.co/datasets/ling99/OCRBench_v2"
BASE = Path(".local/stream-v1/observed-pages")
PARTS = [
    (363481496, "a304e19f589020ba9eb402fa82c44bdb63636392a9f492c7c1b187813afd7876"),
    (395411154, "5c1cc5c6cd86d345bf8ef9c25a53048852f28aee64d96ba1cc5e6c2a7370895f"),
    (229711664, "7c895cf4219ec2ba62826cad4cb92eb7312f88490a582a7c5d076a449a1ff2c5"),
]


def members():
    for i, (n, h) in enumerate(PARTS):
        name = f"test-{i:05d}-of-00003.parquet"
        yield BASE / name, n, h


def check(path, n, h):
    assert not path.is_symlink() and path.stat().st_size == n
    u = sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            u.update(piece)
    assert u.hexdigest() == h
    return path


def main():
    os.umask(0o077)
    BASE.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert not BASE.is_symlink() and BASE.stat().st_mode & 0o077 == 0
    for path, n, h in members():
        if not path.exists():
            url = f"{SOURCE}/resolve/{REVISION}/data/{path.name}"
            with tempfile.NamedTemporaryFile(dir=BASE) as f, requests.get(
                url, timeout=(20, 100), stream=True
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError((path.name, response.status_code))
                for part in response.iter_content(1024 * 1024):
                    if f.tell() + len(part) > n:
                        raise ValueError("Unexpected bytes")
                    f.write(part)
                f.flush()
                os.fsync(f.fileno())
                check(Path(f.name), n, h)
                os.link(f.name, path)
        check(path, n, h)
        print(path.name, n, h, flush=True)


if __name__ == "__main__":
    main()
