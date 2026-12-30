"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path


from research.visual_dialogue import common as c

NAME = "desktop-reading"
R = Path("research/desktop_reading")
A = c.BASE / NAME
W = c.HOME / NAME
S = Path("equisymbol/document_eye")
PLAN = "d15d5746dd487961a62e50a94f74d8447bb7f63ac89b9009cf786dbfda585e6b"
ENGLISH = "baf39f309b504119ef2b55ba81fd046904f1ea6ae27e43e057748787a20014fc"

SEED = 30270116


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 11 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    return t, c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            *more,
        ]
    )


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    assert sum(r.stat().st_size for r in W.rglob("*") if r.is_file()) < 4 << 30
    out = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **values))
    read(stage, out)
    print(stage, out, flush=True)


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def keys(mode):
    assert mode in ("english", "bilingual")
    return (mode + ".zip", mode + ".jsonl.gz")
