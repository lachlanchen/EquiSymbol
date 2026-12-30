"""Verification of the document reader's answer after each page deletion."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.reading_volume import study as old

NAME = "without-page"
R = Path("research/without_page")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "1ccc7583f61b8077e24ed1c3a862d2e3f120756fe099dc274fbe7a3887aa0cce"
CHECK = "91d18c015aca3f08ed24ae9a95e619c8d563916a02fe8c8177ddf97e63ebd7fd"
PAIR = {
    "en": "920aecacbf71fdeb6c19b05a7ed52430064feb2d3eb5c8b28a7317b521f8af58",
    "zh": "0b4558e2495199f5825552daabd4fc7413ce902e55dea5f33ba7fede4e0d3994",
}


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
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            old.R / "study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(old.path("check"), CHECK),
            "equisymbol/page_effect.py",
            "equisymbol/sweep_attention.py",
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
    out = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **values))
    read(stage, out)
    print(stage, out, flush=True)
