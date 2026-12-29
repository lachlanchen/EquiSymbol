"""Fixed course, four input forms, and authenticated training and evaluation."""

import os
from pathlib import Path
from research.press_test import cmrc
from research.reading_refocus import study as old
from research.visual_dialogue import common as c

A = c.BASE / "glyph-measure"
W = c.HOME / "glyph-measure"
R = Path("research/glyph_measure")
PROTOCOL = "01e338ad57531ca0d493d73bd931963ea37d276addd823f220fdaba1f8024291"
COURSE = "730893189bc724798596078300a44515412b8afb2dd3a28f0fdc12bcf68e4a53"
BASE = "db31050cd052f6e56a8abcba243452e52d1a27ea5ce4f4b7f3325b84c9034874"
CONTROL = "baf698004e7e3fbfacab5b6f04d3957dfc7b80d9340ac82b25b81f5b1960125c"
N = 96
FORMS = ("grid", "serif", "jpeg", "book")
PANELS = ("repeated", "additional")
SEEDS = (612330, 612331)
ARMS = ("point", "density", "flow")
RUNS = [a + str(i) for i in (1, 2) for a in ARMS]
ALL = ["original", "older", *RUNS]
SIZE = 24
BATCH = 64
STEPS = 24576
IMAGES = "photographs.zip"
SOURCE = "questions.gz"
GOLD = "evidence.gz"
PROGRAM = Path("equisymbol/glyph_measure.py")
COMMON = [
    old.path("course"),
    old.R / "study.py",
    old.R / "lines.py",
    old.R / "focus.py",
    *old.CORE,
]
FACES = "charts.npz"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *items, gpu=False):
    tick = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (16 if gpu else 11) << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
        and not W.is_symlink()
    )
    return tick, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            c.check(
                A / "method.md",
                "5b3459a28892b77b7528b6de4bf24a002c3fd9aeb66ddc29070a55d7f96e3228",
            ),
            R / "study.py",
            R / "__init__.py",
            c.check(old.path("review"), CONTROL),
            c.check(old.path("course"), COURSE),
            c.check(old.path("focus1"), BASE),
            cmrc.s.R / "cmrc.py",
            cmrc.s.R / "study.py",
            *items,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(d["bindings"])
    return d


def finish(stage, start, b, **kwargs):
    c.verify(b)
    pin = c.save(
        path(stage), dict(stage=stage, cost=c.cost(start), bindings=b, **kwargs)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def asset(d, key):
    return c.check(W / key, d["files"][key])


def rows(d, key):
    return list(c.consume(W / key, d["files"][key]))


def course():
    return old.read("course", COURSE)


def sources(pin):
    data = read("reservation", pin)
    assert data["eligible"] and len(data["populations"]) == 2
    questions = rows(data, SOURCE)
    assert all(
        u["i"] == i and u["panel"] == PANELS[i // N] for i, u in enumerate(questions)
    )
    assert (
        sum(data["populations"].values())
        == len(questions)
        == len({r["id"] for r in questions})
    )
    return data, questions
