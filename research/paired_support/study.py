"""Inputs, checkpoints and raw assets for a native visual refusal policy."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.ink_span import study as energy
from research.quote_or_silence import source as q
from research.visual_evidence import project as project
from equisymbol import paired_support as model

R = Path("research/paired_support")
A = c.BASE / "paired-support"
W = c.HOME / "paired-support"
METHOD = Path("equisymbol/paired_support.py")
PROTOCOL = "271aaefbb7114ee89ca967411c0012423810b7b40c7019a4a2632e48362f6524"
SOURCE = "069d58b61c9629b027bf168cc9f35d425f80dc0c85ad49ce6a16bf5adf1f63fc"
CAL = "04fb00a4d7909710669b3563b6bccbcc4b470eac9c8005b70dd2cfe6ab94edb3"
OLD = "3572503c45bb99156f8047f7c504fabad86d55e90131b6aa38bec8bd80d12ca3"
GRADE = "d4f89bd4e06d40da18bcbdef314000f818ed9a518eb2d0db4f0714b84faae44d"
SEED = 612351
ARMS = ("single", "paired")
PIN = "release.json"
OBS = "states.npz"
SOURCE_FILES = [
    Path("equisymbol") / (k + ".py")
    for k in (
        "evidence_reader",
        "phrase_reader",
        "phrase_runs",
        "phrase_system",
        "phrase_execution",
        "geometry_system",
        "quote_or_silence",
    )
] + [Path("equisymbol/phrase_runs.cpp")]


def path(key):
    return A / (key + ".json")


def begin(key, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(key).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    assert W.resolve() == model.DEFAULT.resolve()
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    pins = [
        R / "study.py",
        R / "__init__.py",
        METHOD,
        *SOURCE_FILES,
        q.HERE / "source.py",
        c.check(A / "protocol.md", PROTOCOL),
        c.check(q.OUT / "source.json", SOURCE),
        c.check(q.OUT / "calibration.json", CAL),
        c.check(q.DEEP, q.READER),
        c.check(q.base.SUMMARY, q.COURSE),
        c.check(c.BASE / "visual-evidence/projection.json", q.base.PLAN),
        *more,
    ]
    return t, c.pins(pins)


def read(key, pin):
    doc = c.read(path(key), pin)
    assert doc["stage"] == key and doc["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(doc["bindings"])
    return doc


def end(key, t, b, *, gpu=None, **kwargs):
    if gpu is not None:
        mark = energy.measure(gpu)
        assert mark["allocated"] < 23 << 30
        kwargs["board"] = mark
    c.verify(b)
    pin = c.save(path(key), dict(stage=key, bindings=b, cost=c.cost(t), **kwargs))
    read(key, pin)
    print(key, pin, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def corpus():
    return [
        q.HERE / "train.py",
        q.base.HERE / "read.py",
        q.base.HERE / "course.py",
        Path("research/reading_transfer/batches.py"),
        Path("research/visual_evidence/project.py"),
        Path("research/visual_evidence/sources.py"),
        Path("research/stream_legend.py"),
    ]


def previous():
    import json

    a = c.read(q.OUT / "seal.json", OLD)
    assert a["calibration"] == CAL and a["source"] == SOURCE
    docs = q.verify(SOURCE)
    assert json.loads((q.OUT / "source.json").read_bytes()) == docs
    return a, docs
