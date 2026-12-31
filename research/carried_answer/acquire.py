"""Fetch the two published 2WikiMultihopQA splits as data. Never load dataset scripts."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import time

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / ".local/stream-v1/carried-answer"
BASE = "https://huggingface.co/datasets/xanhho/2WikiMultihopQA"
REF = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
FILES = {
    "train": (
        343395646,
        "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52",
    ),
    "dev": (
        30056098,
        "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d",
    ),
}


def verify(path, size, digest):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("Expected a regular file with the released length")
    h = sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    if h.hexdigest() != digest:
        raise ValueError("Payload mismatch")
    return path


def source(part):
    return verify(DATA / (part + ".parquet"), *FILES[part])


def take(part):
    import requests

    size, digest = FILES[part]
    name = part + ".parquet"
    dest = DATA / name
    if dest.exists():
        return source(part)
    DATA.mkdir(mode=0o700, exist_ok=True, parents=True)
    if (
        DATA.is_symlink()
        or DATA.stat().st_mode & 0o077
        or DATA.stat().st_uid != os.getuid()
    ):
        raise ValueError("Need a private working directory")
    url = f"{BASE}/resolve/{REF}/{name}"
    with NamedTemporaryFile(dir=DATA) as tmp:
        with requests.get(url, stream=True, timeout=(15, 90)) as resp:
            if resp.status_code != 200 or not resp.url.startswith("https://"):
                raise OSError(f"Could not retrieve {name}, status {resp.status_code}")
            for piece in resp.iter_content(1024 * 1024):
                if tmp.tell() + len(piece) > size:
                    raise ValueError("Payload larger than released file")
                tmp.write(piece)
        tmp.flush()
        verify(tmp.name, size, digest)
        os.link(tmp.name, dest)
    return source(part)


def documents(part):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(source(part))
    columns = [
        "_id",
        "type",
        "question",
        "answer",
        "context",
        "supporting_facts",
        "evidences",
    ]
    for batch in table.iter_batches(columns=columns, batch_size=64, use_threads=False):
        for row in batch.to_pylist():
            for k in columns[-3:]:
                row[k] = json.loads(row[k])
            yield row


def main():
    os.umask(0o077)
    for part, (size, pin) in FILES.items():
        start = time.perf_counter()
        p = take(part)
        print(p.name, size, pin, round(time.perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    main()
