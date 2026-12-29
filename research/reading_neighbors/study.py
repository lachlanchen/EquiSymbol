"""Authenticate the private collection and every fitted dependency."""

from pathlib import Path
import os
from base64 import b64decode
from zipfile import ZipFile
from research.reading_library import study as previous
from research.document_eye import study as z
from research.document_eye.study import c, s as s

A = c.BASE / "reading-neighbors"
W = c.HOME / "reading-neighbors"
R = Path("research/reading_neighbors")
S = z.S
PLAN = "b9df7b360a4085e4eb14dc8df6f3118b35ceb1d5b7ad1cef0cb83cb1e7da6f15"
N = 384
MINIMUM = 256
SEED = 512065
CASES = "cases.gz"
PHOTOS = "images.zip"
HIST = "counts.npy"


def path(name):
    return A / (name + ".json")


def start(stage, *parts, gpu=False):
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and W.stat().st_mode & 0o077 == 0
        and not W.is_symlink()
    )
    c.check(A / "protocol.md", PLAN)
    ts, b = z.begin(
        "neighbors-" + stage,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        S / "neighbors.py",
        S / "observe.py",
        S / "retina.py",
        previous.R / "study.py",
        z.path("streams"),
        z.path("package"),
        *parts,
        gpu=gpu,
    )
    assert int(c.cost(ts)["memory.max"]) <= (20 if gpu else 11) << 30
    return ts, b


def read(stage, pin):
    assert len(pin) == 64
    item = c.read(path(stage), pin)
    assert item["stage"] == stage and item["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(item["bindings"])
    return item


def file(record, name):
    return c.check(W / name, record["files"][name])


def rows(record, name):
    return c.consume(W / name, record["files"][name])


def publish(stage, tick, bound, **items):
    c.verify(bound)
    key = c.save(
        path(stage), dict(stage=stage, bindings=bound, cost=c.cost(tick), **items)
    )
    read(stage, key)
    print(stage, key, flush=True)


def sources(pin):
    doc = read("reservation", pin)
    units = list(rows(doc, CASES))
    assert doc["qualified"] and MINIMUM <= len(units) == doc["n"] <= N
    assert (
        len({u["ink"] for u in units}) == len({u["sha"] for u in units}) == len(units)
    )
    for i, u in enumerate(units):
        u["binary"] = b64decode(u.pop("q"), validate=True)
        assert (
            u["index"] == i
            and u["ink"] == c.digest(u["binary"])
            and len(u["binary"]) <= 96 * 128
        )
    with ZipFile(file(doc, PHOTOS)) as archive:
        assert archive.namelist() == [x["sha"] for x in units]
    return doc, units
