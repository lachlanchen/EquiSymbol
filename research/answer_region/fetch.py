"""Acquire official training and validation archives privately. Never extract arbitrary paths."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter, sleep
from zipfile import ZipFile
import os
import json
import sys
import requests

SOURCE = "https://vizwiz.cs.colorado.edu/VizWiz_final/"
STORE = Path.home() / ".cache/equisymbol/answer-region"
PLAN = "6216251da160f43e6ac4f2794cd819eab0d4fc4c159c9c5e25131aa0c7b8dd51"
ROOT = Path("evidence/stream-v1/answer-region")
SEAL = ROOT / "edition.json"
FILES = {
    "annotations": (
        "VizWiz_grounding/annotations.zip",
        1121580,
        "111d2c-5d6386a812450",
    ),
    "masks": (
        "VizWiz_grounding/binary_masks_png.zip",
        21310411,
        "1452bcb-5d63856f9bc82",
    ),
    "train": ("images/train.zip", 11298421598, "2a1703b5e-59afdc1e58080"),
    "val": ("images/val.zip", 3488913457, "cff49831-59b08b3044b40"),
}
PART = 16 << 20
BLOCK = 1 << 20


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK), b""):
            h.update(chunk)
    return h.hexdigest()


def archive(key):
    return STORE / (key + ".zip")


def part(client, key, start, end):
    name, size, etag = FILES[key]
    headers = {
        "Range": f"bytes={start}-{end}",
        "If-Match": '"' + etag + '"',
        "Accept-Encoding": "identity",
    }
    with client.get(
        SOURCE + name, headers=headers, timeout=(15, 90), stream=True
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
            or response.headers.get("ETag") != '"' + etag + '"'
            or response.url != SOURCE + name
        ):
            raise ValueError(
                f"Unexpected range or edition {key} {start} {response.status_code} {response.headers.get('Content-Range')}"
            )
        data = response.content
        if len(data) != end - start + 1:
            raise IOError("Incomplete range")
        return data


def retry(client, key, offset, end):
    for trial in range(6):
        try:
            return offset, end, part(client, key, offset, end)
        except (requests.RequestException, IOError):
            if trial == 5:
                raise
            sleep(2**trial)


def chunks(client, key, start, size):
    """Three outstanding range reads at most, bounded memory, one writer."""
    with requests.Session() as second, requests.Session() as third, ThreadPoolExecutor(
        3
    ) as workers:
        pending = deque()
        for i, offset in enumerate(range(start, size, PART)):
            if len(pending) == 3:
                yield pending.popleft().result()
            pending.append(
                workers.submit(
                    retry,
                    (client, second, third)[i % 3],
                    key,
                    offset,
                    min(offset + PART, size) - 1,
                )
            )
        while pending:
            yield pending.popleft().result()


def download(client, key):
    start = perf_counter()
    name, size, etag = FILES[key]
    target = archive(key)
    tmp = target.with_suffix(".part")
    if not target.exists():
        with tmp.open("ab") as f:
            if f.tell() > size:
                raise ValueError("Incorrect temporary file length")
            for offset, end, data in chunks(client, key, f.tell(), size):
                if offset != f.tell():
                    raise ValueError("Out-of-order range")
                if f.write(data) != len(data):
                    raise IOError("Short local write")
                f.flush()
                del data
                if offset // PART % 8 == 0 or end == size - 1:
                    print(
                        key, end + 1, size, round(perf_counter() - start, 1), flush=True
                    )
            os.fsync(f.fileno())
        with ZipFile(tmp) as f:
            if len(set(f.namelist())) != len(f.namelist()):
                raise ValueError("Duplicate archive names")
        os.link(tmp, target)
        tmp.unlink()
    if target.stat().st_size != size:
        raise ValueError("Incomplete source")
    with ZipFile(target) as f:
        info = dict(
            url=SOURCE + name,
            bytes=size,
            etag=etag,
            members=len(f.infolist()),
            sha256=digest(target),
        )
    print(
        key,
        info["sha256"],
        info["members"],
        round(perf_counter() - start, 2),
        flush=True,
    )
    return info


def main(*keys):
    os.umask(0o077)
    if digest(ROOT / "protocol.md") != PLAN or not set(keys) <= FILES.keys():
        raise ValueError("Unexpected scope")
    STORE.mkdir(exist_ok=True, parents=True, mode=0o700)
    if STORE.stat().st_mode & 0o077:
        raise ValueError("Use private storage")
    with requests.Session() as client:
        files = {key: download(client, key) for key in (keys or FILES)}
    if not keys:
        doc = dict(
            source="VizWiz-VQA-Grounding, Chen et al., CVPR 2022",
            license="https://creativecommons.org/licenses/by/4.0/",
            page="https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/",
            protocol=PLAN,
            files=files,
        )
        raw = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
        if SEAL.exists():
            if SEAL.read_bytes() != raw:
                raise ValueError("Edition mismatch")
        else:
            with SEAL.open("xb") as f:
                f.write(raw)
            SEAL.chmod(0o644)
        print("edition", digest(SEAL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
