"""Obtain the research-only test conversion by immutable revision and LFS digest."""

from pathlib import Path
import time
import requests
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha

PUB = Path("evidence/stream-v1/handwriting/recognition/stust/")
HOME = Path(".local/stream-v1/handwriting/recognition/stust/")
SRC = Path(".local/stream-v1/materials/stust")
NAME = "AlienKevin/STUSTEECS_Chinese_MNIST"
REV = "e844da9b320285a407ea06cc0f42f03bba31c404"
PIN = "467e32d458657e9c8f26da5ac472940e76ffcea88799b99f1c4afd9633d9542d"
CANON = "https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist"
ITEM = "stusteecs_test.parquet"
ARCHIVE = SRC / ITEM
FILE = "fc5973519bee4cf290d95c9e4e50304a4c2405c0e079eb77aaf34abe2a04da93"
REPORT = PUB / "archive.json"


def authenticate():
    if not __debug__ or sha(PUB / "sources.md") != PIN:
        raise ValueError("Source plan mismatch")


def main():
    authenticate()
    start = time.perf_counter()
    root = cpu()
    if REPORT.exists():
        raise FileExistsError("One receipt per conversion")
    SRC.mkdir(exist_ok=True, parents=True, mode=0o700)
    api = f"https://huggingface.co/api/datasets/{NAME}/tree/{REV}"
    files = {r["path"]: r for r in requests.get(api, timeout=30).json()}
    assert files[ITEM]["size"] == 140795171 and files[ITEM]["lfs"]["oid"] == FILE
    got = {}
    for name in ("README.md", ITEM):
        entry = files[name]
        target = SRC / name
        url = f"https://huggingface.co/datasets/{NAME}/resolve/{REV}/{name}"
        if not target.exists():
            tmp = target.with_suffix(".partial")
            with requests.get(url, stream=True, timeout=(20, 110)) as r:
                if r.status_code != 200:
                    raise IOError(f"Publisher release returned HTTP {r.status_code}")
                with tmp.open("wb") as f:
                    for block in r.iter_content(1 << 20):
                        if f.tell() + len(block) > entry["size"]:
                            raise ValueError("Oversize")
                        f.write(block)
            if tmp.stat().st_size != entry["size"] or (name == ITEM and sha(tmp) != FILE):
                raise IOError("Truncated or unrecognised file")
            tmp.chmod(0o600)
            tmp.replace(target)
        assert target.stat().st_size == entry["size"]
        if name == ITEM:
            assert sha(target) == FILE
        else:
            import hashlib

            data = target.read_bytes()
            assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == entry["oid"]
            assert CANON in data.decode() and "cc-by-nc-4.0" in data.decode().lower()
        got[name] = dict(url=url, size=entry["size"], sha256=sha(target), oid=entry["oid"])
    write(
        REPORT,
        dict(
            origin=CANON,
            revision=REV,
            repository=NAME,
            license="CC BY-NC 4.0",
            use="noncommercial evaluation only",
            sources=PIN,
            program=sha(__file__),
            files=got,
            cost=receipt(root, start),
        ),
    )
    print("checked", sha(REPORT))


if __name__ == "__main__":
    main()
