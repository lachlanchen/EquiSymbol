"""Only aggregate results leave the workstation."""

from pathlib import Path
import os
from base64 import b64decode
from zipfile import ZipFile
from research.document_eye import study as z
from research.document_eye.study import c

A = c.BASE / "reading-library"
W = c.HOME / "reading-library"
R = Path("research/reading_library")
S = z.S
PRIOR = "b68f256bebdf0387090b503703c5ef35209b21a88ecf1aed16a08bc12e889c16"
RULE = "70c922ffa496306684ddda4c6bde652a14e507654de2196669b9fdb6724f850b"
QUESTIONS = "questions.gz"
PHOTOS = "volume.zip"
N = 512
SEED = 512063


def path(stage):
    return A / (stage + ".json")


def start(stage, *extra, gpu=False):
    tick = c.start()
    v = os.getenv("CUDA_VISIBLE_DEVICES", "")
    assert v == "0" if gpu else v in ("", "-1")
    assert (
        int(c.cost(tick)["memory.max"]) <= (20 if gpu else 11) << 30
        and not path(stage).exists()
    )
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    c.check(A / "protocol.md", RULE)
    c.check(z.path("reservation"), PRIOR)
    return tick, c.common() | c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            z.R / "study.py",
            z.R / "raw.py",
            z.path("reservation"),
            S / "index.py",
            *extra,
        ]
    )


def read(stage, pin):
    assert len(pin) == 64
    item = c.read(path(stage), pin)
    assert item["stage"] == stage and item["bindings"][str(A / "protocol.md")] == RULE
    c.verify(item["bindings"])
    return item


def file(item, k):
    return c.check(W / k, item["files"][k])


def rows(item, k):
    return c.consume(W / k, item["files"][k])


def publish(stage, tick, b, **fields):
    c.verify(b)
    pin = c.save(
        path(stage), dict(stage=stage, cost=c.cost(tick), bindings=b, **fields)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def collection(pin):
    r = read("roster", pin)
    assert r["n"] == N and r["prior"] == PRIOR
    units = list(rows(r, QUESTIONS))
    assert (
        len(units)
        == len({u["page"] for u in units})
        == len({u["ink"] for u in units})
        == N
    )
    order = sorted(u["sha"] for u in units)
    assert len(set(order)) == N
    for i, u in enumerate(units):
        u["binary"] = b64decode(u.pop("q"), validate=True)
        assert c.digest(u["binary"]) == u["ink"] and 0 < len(u["binary"]) <= 96 * 128
        assert u["index"] == i and 0 <= u["page"] < N and order[u["page"]] == u["sha"]
    with ZipFile(file(r, PHOTOS)) as photos:
        assert photos.namelist() == order
    return r, units


def pixel(handle, u):
    im = handle.read(u["sha"])
    assert c.digest(im) == u["sha"]
    return im
