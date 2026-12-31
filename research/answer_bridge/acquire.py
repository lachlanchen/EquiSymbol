"""Acquire one immutable publisher archive and hash only the admitted splits."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import requests

from research.visual_dialogue import common as c

NAME = "answer-bridge"
A = c.BASE / NAME
W = c.HOME / NAME
ROOT = Path("research/answer_bridge")
PLAN = "3c026dbe15789f90a0defdad2c596bd9f10f4dffb7de646f85325ba1b59f6d43"
RELEASE = "https://github.com/StonyBrookNLP/musique"
SOURCE = "https://drive.usercontent.google.com/download?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t"
MIRROR = "https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/763b65f844118a148e92bb88e7de5cb191b4c5dc"
EXPECTED = {
    "train": (
        241046755,
        "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    ),
    "dev": (
        30439728,
        "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    ),
}
ARCHIVE = W / "musique_data_v1.0.zip"
MAX = 300 << 20
ADDRESS = A / "edition.json"


def retrieve():
    if ARCHIVE.exists():
        assert not ARCHIVE.is_symlink() and ARCHIVE.stat().st_size < MAX
        return
    with NamedTemporaryFile(dir=W) as f:
        with requests.get(SOURCE, stream=True, timeout=(15, 90)) as r:
            r.raise_for_status()
            assert r.headers["Content-Type"] in (
                "application/octet-stream",
                "application/zip",
            )
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                if f.tell() > MAX:
                    raise ValueError("Unexpected release size")
        f.flush()
        os.fsync(f.fileno())
        with ZipFile(f.name) as z:
            assert len(z.infolist()) < 200
        os.link(f.name, ARCHIVE)


def address(z, base, limit):
    (m,) = [
        v
        for v in z.infolist()
        if Path(v.filename).name == base and "__MACOSX" not in v.filename
    ]
    if m.file_size > limit:
        raise ValueError("Unexpected member size")
    h = sha256()
    with z.open(m) as src:
        while data := src.read(1 << 20):
            h.update(data)
    return dict(file=m.filename, size=m.file_size, sha256=h.hexdigest())


def acquire():
    assert __debug__ and not ADDRESS.exists()
    tick = c.start()
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True)
    assert (
        W.is_dir() and W.stat().st_uid == os.getuid() and not W.stat().st_mode & 0o077
    )
    bindings = c.pins([c.check(A / "source.md", PLAN), ROOT / "acquire.py"])
    retrieve()
    with ZipFile(ARCHIVE) as z:
        items = {
            k: address(z, f"musique_ans_v1.0_{k}.jsonl", 600 << 20) for k in EXPECTED
        }
        items["excluded"] = address(
            z, "dev_test_singlehop_questions_v1.0.json", 64 << 20
        )
        for key, (size, pin) in EXPECTED.items():
            if (items[key]["size"], items[key]["sha256"]) != (size, pin):
                raise ValueError(f"Different release for {key!r}: {items[key]}")
    cost = c.cost(tick)
    assert cost["memory.swap.peak"] == "0" and int(cost["memory.max"]) <= 3 << 30
    c.verify(bindings)
    doc = dict(
        verified=True,
        archive=c.sha(ARCHIVE),
        bytes=ARCHIVE.stat().st_size,
        members=items,
        cost=cost,
        url=SOURCE,
        publisher=RELEASE,
        mirror=MIRROR,
        bindings=bindings,
        credit="Trivedi et al. (2022), MuSiQue, TACL",
        license="CC BY 4.0",
    )
    print(c.save(ADDRESS, doc), flush=True)


if __name__ == "__main__":
    acquire()
