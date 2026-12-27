"""Acquire the single DocVQA archive, resume it and verify its published checksum."""

from pathlib import Path
import hashlib
import os
import shutil
import time
import json
from contextlib import closing
import fcntl

import requests

URL = "https://dataset-bj.cdn.bcebos.com/qianyan/dureader_vis_docvqa.tar.gz"
REFERENCE = "https://github.com/baidu/DuReader/blob/master/DuReader-vis/README.md"
SIZE = 16150744571
MD5 = "03559a8d01b3939020c71d4fec250926"
W = Path(".local/stream-v1/document-eye")
ARCHIVE = W / "dureader_vis_docvqa.tar.gz"
BUFFER = 2**20


def update(start, session, fd):
    n = fd.tell()
    assert 0 <= n <= SIZE
    retries = 0
    start_size = n
    clock = time.monotonic()
    while n < SIZE:
        if shutil.disk_usage(W).free < 180 * 2**30:
            raise OSError("Limited free disk space")
        end = min(SIZE, n + 128 * BUFFER) - 1
        try:
            with closing(
                session.get(
                    URL,
                    headers={
                        "Range": f"bytes={n}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    timeout=(18, 75),
                    stream=True,
                )
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers["Content-Range"] != f"bytes {n}-{end}/{SIZE}"
                ):
                    raise ValueError("Archive size or range changed")
                for block in r.iter_content(BUFFER):
                    if n + len(block) > end + 1:
                        raise ValueError("Overlong response")
                    if fd.write(block) != len(block):
                        raise OSError("Short write")
                    n += len(block)
                assert n == end + 1
            retries = 0
            fd.flush()
            print(
                n,
                "of",
                SIZE,
                round((n - start_size) / BUFFER / (time.monotonic() - clock), 2),
                "MiB/s",
                round(time.time() - start, 2),
                "seconds",
                flush=True,
            )
        except requests.RequestException as err:
            print(type(err).__name__, "at", n, flush=True)
            retries += 1
            if retries > 6:
                raise
            time.sleep(2**retries)
    os.fsync(fd.fileno())


def validate(file):
    m = hashlib.md5(usedforsecurity=False)
    d = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(BUFFER * 2), b""):
            m.update(block)
            d.update(block)
        if f.tell() != SIZE or m.hexdigest() != MD5:
            raise IOError("Archive or published checksum differs")
    return d.hexdigest()


def main():
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    start = time.time()
    part = ARCHIVE.with_suffix(".partial")
    with (W / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not ARCHIVE.exists():
            with part.open("ab") as fd, requests.Session() as session:
                update(start, session, fd)
            auth = validate(part)
            os.rename(part, ARCHIVE)
        else:
            auth = validate(ARCHIVE)
        receipt = dict(
            url=URL,
            publisher=REFERENCE,
            bytes=SIZE,
            published_md5=MD5,
            sha256=auth,
            ended=time.time(),
            elapsed=time.time() - start,
        )
        with (W / "acquired.jsonl").open("a") as f:
            print(json.dumps(receipt), file=f)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
