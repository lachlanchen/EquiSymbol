"""Fetch public annotation editions with exact source lengths and origin ETags."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import requests

A = Path("evidence/stream-v1/printed-address")
R = Path("research/printed_address")
W = Path.home() / ".cache" / "equisymbol" / "printed-address"
DATA = W / "source"
RECEIPT = A / "edition.json"
PLAN = "dab97c1a739b7f19acb9a11a741b03fe09afbb334c23177ea52b89a3552c7b03"
HOST = "https://dl.fbaipublicfiles.com/textvqa/"
PUBLIC = {
    "TextVQA_0.5.1_train.json": (
        "data/",
        21634937,
        "b634b20b4d83237b2aff97a2943db655-2",
    ),
    "TextVQA_0.5.1_val.json": ("data/", 3116162, "90f839369ad2177b4b76610438603a6a"),
    "TextOCR_0.1_train.json": (
        "data/textocr/",
        279887401,
        "9417cda2d285278e8695d014b2691943-18",
    ),
    "TextOCR_0.1_val.json": (
        "data/textocr/",
        40028022,
        "4d1e92b82051bd8743388972dd054ff3-3",
    ),
    "train_val_images.zip": (
        "images/",
        7072297970,
        "79ddfdcdb3f40b3466b9c0dc2f0cda25-68",
    ),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fd:
        while x := fd.read(4 << 20):
            h.update(x)
    return h.hexdigest()


def obtain(session, name):
    start = time.monotonic()
    directory, length, tag = PUBLIC[name]
    url = HOST + directory + name
    out = DATA / name
    temp = DATA / (name + ".partial")
    if not out.exists():
        offset = temp.stat().st_size if temp.exists() else 0
        if not 0 <= offset <= length:
            raise ValueError("Wrong temporary file length")
        attempts = 0
        while offset < length:
            last = min(offset + (64 << 20), length) - 1
            try:
                with session.get(
                    url,
                    headers={
                        "Range": f"bytes={offset}-{last}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(20, 80),
                ) as reply:
                    reply.raise_for_status()
                    if reply.headers.get("ETag", "").strip('"') != tag:
                        raise ValueError("Edition changed")
                    if reply.status_code == 206:
                        if (
                            reply.headers.get("Content-Range")
                            != f"bytes {offset}-{last}/{length}"
                        ):
                            raise ValueError("Range mismatch")
                    elif reply.status_code != 200 or offset != 0 or last + 1 != length:
                        raise ValueError("Expected specified range")
                    with temp.open("ab") as fd:
                        for block in reply.iter_content(1 << 20):
                            fd.write(block)
                        fd.flush()
                        os.fsync(fd.fileno())
                if temp.stat().st_size != last + 1:
                    raise OSError("Short response")
                offset = last + 1
                attempts = 0
                if offset % (512 << 20) == 0:
                    print(name, offset, flush=True)
            except (requests.RequestException, OSError):
                attempts += 1
                if attempts >= 5:
                    raise
                offset = temp.stat().st_size if temp.exists() else 0
                time.sleep(2**attempts)
        temp.rename(out)
    if out.stat().st_size != length:
        raise ValueError("Wrong source length")
    info = dict(url=url, size=length, etag=tag, sha256=sha(out))
    print(name, round(time.monotonic() - start, 2), info["sha256"], flush=True)
    return info


def sealed(digest, keys=None):
    if not digest or sha(RECEIPT) != digest or sha(A / "protocol.md") != PLAN:
        raise ValueError("Source seal required")
    meta = json.loads(RECEIPT.read_bytes())
    if (
        meta["plan"] != PLAN
        or meta["fetch"] != sha(Path(__file__))
        or set(meta["sources"]) != set(PUBLIC)
    ):
        raise ValueError("Different editions")
    for name in PUBLIC if keys is None else keys:
        folder, n, tag = PUBLIC[name]
        p = DATA / name
        expected = dict(url=HOST + folder + name, size=n, etag=tag, sha256=sha(p))
        if expected != meta["sources"][name] or p.stat().st_size != n:
            raise ValueError("Source mismatch")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if not args.download or sha(A / "protocol.md") != PLAN or RECEIPT.exists():
        raise RuntimeError("Supply --download after registration, before sealing")
    os.umask(0o077)
    DATA.mkdir(parents=True, mode=0o700, exist_ok=True)
    if DATA.stat().st_mode & 0o077 or W.stat().st_mode & 0o077:
        raise RuntimeError("Require private storage")
    with requests.Session() as session:
        records = {name: obtain(session, name) for name in PUBLIC}
    with RECEIPT.open("x") as fd:
        json.dump(
            dict(plan=PLAN, fetch=sha(Path(__file__)), sources=records),
            fd,
            indent=2,
            sort_keys=True,
        )
        fd.write("\n")
    RECEIPT.chmod(0o644)
    print("edition", sha(RECEIPT), flush=True)


if __name__ == "__main__":
    main()
