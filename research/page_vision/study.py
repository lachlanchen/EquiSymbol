"""Custody and release of the page reader experiments."""

from pathlib import Path
import os
from base64 import b64decode
from zipfile import ZipFile

from research.mark_transfer import study as m
from research.mark_transfer.study import prior, z, c, s, previous
from research.document_eye import package

A = c.BASE / "page-vision"
W = c.HOME / "page-vision"
R = Path("research/page_vision")
S = z.S
PLAN = "55b01756410bb7289cdb677b6fd7101f322112422b68a19a8d3d6469d037f400"
CASES = "remainder.gz"
PHOTOS = "remainder.zip"
SETS = ("screen", "neighbors", "last")
ARMS = ("local", "context", "predict", "code")
SEED = 512310
DRAWS = 512311
PROGRAM = S / "full_vision.py"
STATE = "calibrated"
FEATURES = "observations.u8"
ARCHIVE = "slices.npy"
CODE = Path("equisymbol/code.py")
ENERGY = s


def path(k):
    return A / (k + ".json")


def start(k, *items, gpu=False):
    tick = c.start()
    assert not path(k).exists()
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert int(c.cost(tick)["memory.max"]) <= ((20 if gpu else 11) << 30)
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    inputs = [
        R / "study.py",
        R / "__init__.py",
        c.check(A / "protocol.md", PLAN),
        z.R / "study.py",
        z.R / "raw.py",
        m.R / "study.py",
        prior.R / "study.py",
        previous.R / "study.py",
        m.path("reservation"),
        prior.path("reservation"),
        previous.path("roster"),
        z.path("reservation"),
        z.path("streams"),
        z.path("package"),
        *items,
    ]
    return tick, c.common() | c.pins(inputs)


def model_code():
    return [
        PROGRAM,
        CODE,
        R / "batches.py",
        S / "retina.py",
        S / "observe.py",
        prior.R / "population.py",
        z.R / "atlas.py",
        z.R / "streams.py",
        z.R / "pathways.py",
        *package.contract(),
        path("reservation"),
    ]


def record(k, pin):
    d = c.read(path(k), pin)
    assert d["stage"] == k and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(k, t, b, **data):
    c.verify(b)
    h = c.save(path(k), dict(stage=k, bindings=b, cost=c.cost(t), **data))
    record(k, h)
    print(k, h, flush=True)


def file(d, k):
    return c.check(W / k, d["files"][k])


def rows(d, k):
    return c.consume(W / k, d["files"][k])


def units(pin):
    d = record("reservation", pin)
    first, a = m.sources(d["screen"])
    second, b = prior.sources(d["neighbors"])
    last = list(rows(d, CASES))
    for i, u in enumerate(last):
        u["binary"] = b64decode(u.pop("q"), validate=True)
        assert u["index"] == i and c.digest(u["binary"]) == u["ink"]
    assert d["n"] == [len(a), len(b), len(last)]
    assert d["archive"] == first["archive"] == second["archive"]
    groups = dict(
        screen=(a, m.file(first, m.PHOTOS)),
        neighbors=(b, prior.file(second, prior.PHOTOS)),
        last=(last, file(d, PHOTOS)),
    )
    for data, where in groups.values():
        with ZipFile(where) as zf:
            assert zf.namelist() == [q["sha"] for q in data]
    for k in ("sha", "qid", "ink", "row"):
        assert len({u[k] for data, _ in groups.values() for u in data}) == sum(d["n"])
    return d, groups
