"""Obtain exact public data shards for local research, without a second cache."""

from hashlib import sha256
import json
from pathlib import Path
import os
import shutil
import sys
import time
import requests

PUBLIC = Path("evidence/stream-v1/document-reading")
PRIVATE = Path(".local/stream-v1/document-reading")
INDEX = PUBLIC / "files.json"
SIGNATURE = "89c6f57098e17f85c7007e4c5f35677065727fefbdbf2e64b4158e3d88e2df68"
CHUNK = 1 << 20


def checksum(path):
    h = sha256()
    with path.open("rb") as handle:
        for more in iter(lambda: handle.read(CHUNK), b""):
            h.update(more)
    return h.hexdigest()


def entries(group):
    if not __debug__ or checksum(INDEX) != SIGNATURE:
        raise ValueError("Wrong image or weak transcription release")
    source, split = {
        "training": ("pages", "train"),
        "boxes": ("words", "train"),
        "validation": ("pages", "validation"),
    }[group]
    records = json.loads(INDEX.read_bytes())[source]
    for key, entry in records["files"].items():
        if key.startswith(split + "-"):
            path = PRIVATE / "data" / source / (key + ".parquet")
            url = (
                "https://huggingface.co/datasets/{source}/resolve/{revision}/".format(**records)
                + entry["path"]
            )
            yield path, url, entry


def valid(path, entry):
    return path.is_file() and path.stat().st_size == entry["size"] and checksum(path) == entry["sha256"]


def obtain(path, url, entry, rate):
    if path.exists():
        if not valid(path, entry):
            raise ValueError("Preserve and inspect differing shard")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    size = entry["size"]
    if shutil.disk_usage(path.parent).free < (56 << 30) + size:
        raise RuntimeError("Keep reserved space available for the training jobs")
    for attempt in range(5):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset >= size:
            break
        start = time.monotonic()
        sent = 0
        try:
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, stream=True, headers=headers, timeout=(16, 48)) as wire:
                if wire.status_code not in (200, 206):
                    raise OSError("Server returned status " + str(wire.status_code))
                if wire.status_code == 206:
                    if wire.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                        raise ValueError("Unexpected partial range")
                else:
                    offset = 0
                with tmp.open("ab" if offset else "wb") as f:
                    for block in wire.iter_content(CHUNK):
                        if not block:
                            continue
                        sent += len(block)
                        if offset + sent > size:
                            raise ValueError("Oversized response")
                        f.write(block)
                        wait = sent / (rate * CHUNK) - (time.monotonic() - start)
                        if wait > 0:
                            time.sleep(wait)
        except (OSError, requests.RequestException) as issue:
            print("transfer interrupted", path.name, type(issue).__name__, flush=True)
            if attempt < 4:
                time.sleep(2**attempt)
    if not valid(tmp, entry):
        raise ValueError("Incomplete or different data at " + str(tmp))
    os.link(tmp, path)
    tmp.unlink()


def verify(group):
    out = []
    for path, _, entry in entries(group):
        if not valid(path, entry):
            raise ValueError("Missing authenticated " + str(path))
        out.append(path)
    if len(out) != {"training": 12, "boxes": 13, "validation": 6}[group]:
        raise ValueError("Missing parts")
    return out


def main(*groups):
    os.umask(0o077)
    for key in groups:
        for path, url, e in entries(key):
            t = time.monotonic()
            obtain(path, url, e, rate=14)
            print(
                "verified",
                key,
                path.name,
                e["size"],
                e["sha256"][:12],
                round(time.monotonic() - t, 1),
                flush=True,
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
