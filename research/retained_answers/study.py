"""Resource and provenance checks for retention under changes of passage frequency."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.answer_address import study as orig

from research.paired_refusal import study as first

FIRST_FIT = "009866d54c62dc22d9cd7502ba780af5b0c3a3abb3935315a60130b3946c9891"
DEV = "9c98e3c901c30dcee622548924b8431472a6dbde9ca3bbf2f5f5dd24db09e615"
NAME = "retained-answers"
R = Path("research/retained_answers")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "373a225bdf2450c0359a19eeaca439f3112dc2412429935d7f931f3f39f5422e"
BASE = "8772e5c4685cbd065a9c476023f8ad0e6e22154d89ec48a0a4d45a4f55424935"
CAL = "a09fe45d07c802c0b70095d1456e4ce774d937a61a84094c5ba2f68da4b7fb83"
SEED = 30270310


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert __debug__ and not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    b = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            A / "kernel.json",
            A / "law.md",
            R / "__init__.py",
            R / "study.py",
            R / "policy.py",
            first.R / "policy.py",
            first.R / "study.py",
            "research/visual_dialogue/common.py",
            "research/formal/RetainedAnswers.lean",
            "tests/test_retained_answers.py",
            orig.R / "study.py",
            orig.R / "calibrate.py",
            E / "responsive_page.py",
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 2 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
