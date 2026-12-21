"""Reconstruct the pinned public checkpoint in shared storage. No model execution."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha1, sha256
from pathlib import Path
import json
import os
from shutil import disk_usage
import time

import requests

PIN = "53012dfdde6d03021c07b7ae34f4533f1bd64470c00ab0a23ef501d6e990bc2c"
PATH = Path("evidence/stream-v1/reading-field/source.json")
SOURCE = Path.home() / ".cache/equisymbol/reading-field/Qwen3-VL-8B-Instruct"
PRIOR = Path(".local/multimodal/base")
CHUNK = 16 << 20


def spec():
    data = PATH.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Check the upstream manifest")
    return json.loads(data)


def verify(path, f):
    n = f["size"]
    if path.stat().st_size != n:
        raise ValueError(f"Wrong size for {path.name}")
    lfs = f["sha256"]
    h = sha256() if lfs else sha1(f"blob {n}\0".encode())
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(2 << 20), b""):
            h.update(b)
    if h.hexdigest() != (lfs or f["git"]):
        raise ValueError(f"Changed {path.name}")


def readpart(url, a, b, n):
    for i in range(6):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={a}-{b-1}", "Accept-Encoding": "identity"},
                timeout=(15, 65),
                stream=True,
            ) as r:
                if (
                    r.status_code == 206
                    and r.headers.get("Content-Range") == f"bytes {a}-{b-1}/{n}"
                ):
                    body = r.content
                elif r.status_code == 200 and a == 0 and n == b:
                    body = r.content
                else:
                    raise ValueError(
                        f"HTTP {r.status_code}, requested {a}:{b}, returned "
                        + str(r.headers.get("Content-Range"))
                    )
                if len(body) == b - a:
                    return body
                raise ValueError("Unexpected length")
        except (requests.RequestException, ValueError) as exc:
            if i == 5:
                raise OSError(
                    f"Range unavailable at {a}, {type(exc).__name__}"
                ) from None
            print(
                "retry",
                url.split("/")[-1],
                a,
                i,
                type(exc).__name__,
                str(exc)[:65] if isinstance(exc, ValueError) else "",
                flush=True,
            )
            time.sleep(2**i)
    raise RuntimeError()


def retrieve(name, f, root):
    dst = SOURCE / name
    src = PRIOR / name
    if dst.is_file():
        verify(dst, f)
        print(name, "verified", flush=True)
        return
    if src.is_file() and src.stat().st_size == f["size"]:
        try:
            verify(src, f)
        except ValueError:
            pass
        else:
            dst.symlink_to(src.resolve())
            print(name, "reused", flush=True)
            return
    n = f["size"]
    partial = SOURCE / (name + ".part")
    idx = SOURCE / (name + ".parts")
    done = set()
    if partial.exists() and idx.exists():
        done = {int(x) for x in idx.read_text().splitlines()}
    else:
        if disk_usage(SOURCE).free < n + (30 << 30):
            raise OSError("Insufficient room")
        with partial.open("wb") as p:
            p.truncate(n)
    if partial.stat().st_size != n:
        raise OSError("Changed partial")
    start = time.perf_counter()
    fetched = 0
    with partial.open("r+b") as p, idx.open("a") as log, ThreadPoolExecutor(
        max_workers=2
    ) as pool:

        def acquire(a):
            b = min(n, a + CHUNK)
            z = readpart(root + name, a, b, n)
            if os.pwrite(p.fileno(), z, a) != len(z):
                raise OSError("Short write")
            return a, b

        jobs = [pool.submit(acquire, a) for a in range(0, n, CHUNK) if a not in done]
        for j, job in enumerate(as_completed(jobs), 1):
            try:
                a, b = job.result()
            except Exception:
                for pending in jobs:
                    pending.cancel()
                raise
            fetched += b - a
            os.fdatasync(p.fileno())
            print(a, file=log, flush=True)
            if j % 12 == 0 or j == 1 or j == len(jobs):
                print(
                    name,
                    j,
                    len(jobs),
                    round(fetched / (time.perf_counter() - start) / 1e6, 2),
                    "MB/s",
                    flush=True,
                )
    verify(partial, f)
    partial.rename(dst)
    idx.unlink()


def main():
    SOURCE.mkdir(exist_ok=True, parents=True)
    release = spec()
    root = "https://huggingface.co/{source}/resolve/{revision}/".format(**release)
    for name, f in sorted(release["files"].items(), key=lambda x: x[1]["size"]):
        retrieve(name, f, root)
    print("verified", PIN, flush=True)


if __name__ == "__main__":
    main()
