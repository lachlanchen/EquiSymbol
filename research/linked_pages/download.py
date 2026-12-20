"""Fetch the six original CORD v2 shards without interpreting any labels."""

from hashlib import sha256
from pathlib import Path
import os
import sys
import time
import requests

from research.visual_dialogue import common as c

REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
BASE = f"https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/{REVISION}/"
CACHE = Path.home() / ".cache/equisymbol/cord-v2" / REVISION
FILES = {
    "data/test-00000-of-00001-9c204eb3f4e11791.parquet": [
        "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7",
        234202795,
    ],
    "data/train-00000-of-00004-b4aaeceff1d90ecb.parquet": [
        "da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc",
        490224630,
    ],
    "data/train-00001-of-00004-7dbbe248962764c5.parquet": [
        "cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e",
        441418432,
    ],
    "data/train-00002-of-00004-688fe1305a55e5cc.parquet": [
        "591e2db8fe8b1d364b054f46e8c375b7f00e72578914ba46a573b6858162cab2",
        443802181,
    ],
    "data/train-00003-of-00004-2d0cd200555ed7fd.parquet": [
        "1ffd9de8d6fbcee7630fd4cdfedff05b9b7fabc0fae4fc17557c5fe7cf178748",
        455555434,
    ],
    "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet": [
        "0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15",
        242080800,
    ],
}
E = c.BASE / "linked-pages"
W = c.HOME / "linked-pages"
R = Path("research/linked_pages")
SEED = 1200387


def acquire(name, expected, size):
    dst = CACHE / name
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        c.check(dst, expected)
        return
    tmp = dst.with_suffix(".partial")
    for attempt in range(5):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError("Oversized temporary shard")
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(
                BASE + name, headers=headers, stream=True, timeout=(10, 120)
            ) as resp:
                if resp.status_code == 200:
                    action = "wb"
                elif resp.status_code == 206 and resp.headers[
                    "Content-Range"
                ].startswith(f"bytes {offset}-"):
                    action = "ab"
                else:
                    print("http", resp.status_code, name, attempt, flush=True)
                    continue
                with tmp.open(action) as fp:
                    for chunk in resp.iter_content(1024 * 1024):
                        if chunk:
                            if fp.tell() + len(chunk) > size:
                                raise ValueError("Size bound")
                            fp.write(chunk)
                    os.fsync(fp.fileno())
        except requests.RequestException as exc:
            print("retry", type(exc).__name__, name, attempt, flush=True)
    if not tmp.exists() or tmp.stat().st_size != size:
        raise RuntimeError("Incomplete shard " + name)
    c.check(tmp, expected)
    tmp.rename(dst)


def manifest(pin):
    return c.read(E / "distribution.json", pin)


def paths(split):
    if split not in ("train", "validation", "test"):
        raise ValueError(split)
    for name, (expected, size) in FILES.items():
        if not name.startswith(f"data/{split}-"):
            continue
        path = c.check(CACHE / name, expected)
        if path.stat().st_size != size:
            raise ValueError("Wrong file length")
        yield path


def download(pin):
    start = time.monotonic()
    if os.getenv("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CPU only")
    protocol = c.check(E / "protocol.md", pin)
    dest = E / "distribution.json"
    if dest.exists():
        raise FileExistsError(dest)
    for name in sorted(FILES, key=lambda k: (not k.startswith("data/train"), k)):
        acquire(name, *FILES[name])
        print("verified", name, FILES[name][1], flush=True)
    digest = sha256(c.orjson.dumps(FILES, option=c.orjson.OPT_SORT_KEYS)).hexdigest()
    print(
        c.save(
            dest,
            dict(
                bindings={str(protocol): pin, **c.pins([R / "download.py"])},
                repo="naver-clova-ix/cord-v2",
                revision=REVISION,
                license="CC BY 4.0",
                files=FILES,
                manifest=digest,
                total=sum(q[1] for q in FILES.values()),
                elapsed_s=time.monotonic() - start,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    download(*sys.argv[1:])
