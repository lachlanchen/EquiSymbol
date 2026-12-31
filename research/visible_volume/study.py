"""Study-wide pins. The search stage does not open previous rankings."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.long_documents import study as d

NAME = "visible-volume"
BASE = c.BASE / NAME
WORK = c.HOME / NAME
R = Path("research/visible_volume")
APP = Path("equisymbol/visible_book.py")
PLAN = "c4876b28ac76934e9a240a6b80ff87bf8e81d6cc35cc01b0451c04d0ff62f1f5"
ORIGINAL = "7358a2be5c2f65123ffa78ddd14207f4a8d8d57b376f834f7c114f17252225c8"
ORDER = "639c1427faf1760592c15cb8f4f315657c2492aad092356e723472de03ccfb8c"
RANKS = WORK / "pages.gz"
RESPONSES = WORK / "replies.gz"
SCORES = WORK / "scores.gz"
METHODS = ("match", "bm25", "full", "typed", "displaced")
SEED = 20270105


def file(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    data = c.read(file(stage), pin)
    c.verify(data["bindings"])
    assert (
        data["stage"] == stage and data["bindings"][str(BASE / "protocol.md")] == PLAN
    )
    return data


def start(stage, *more, small=True):
    os.umask(0o077)
    t = c.start()
    assert not file(stage).exists()
    if small:
        assert int(c.cost(t)["memory.max"]) <= 10 << 30
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not WORK.is_symlink()
        and WORK.stat().st_uid == os.getuid()
        and not WORK.stat().st_mode & 0o077
    )
    b = c.pins(
        [
            c.check(BASE / "protocol.md", PLAN),
            R / "__init__.py",
            R / "study.py",
            APP,
            d.R / "study.py",
            c.check(d.path("reservation"), ORIGINAL),
            "research/visual_dialogue/common.py",
            *more,
        ]
    )
    return t, b


def end(stage, t, b, **extra):
    c.verify(b)
    cost = c.cost(t)
    private = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    assert (
        private < 4 << 30
        and int(cost["memory.swap.peak"]) == 0
        and cost["wall_s"] <= 14400
    )
    pin = c.save(
        file(stage),
        dict(stage=stage, bindings=b, cost=cost, private_bytes=private, **extra),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def sources():
    return d.roster(d.read("reservation", ORIGINAL))


def ranks(pin):
    ledger = read("rank", pin)
    cases = sources()
    actual = list(c.consume(RANKS, ledger["ranks"]))
    assert len(cases) == len(actual) == ledger["documents"] == 64
    assert sum(r["count"] for r in cases) == 3645
    assert sum(len(r["questions"]) for r in cases) == 112
    for item, new in zip(cases, actual, strict=True):
        assert item["group"] == new["group"] and item["sha"] == new["summary"]["pdf"]
        assert item["count"] == len(new["headers"]) == new["summary"]["pages"]
        for q, a in zip(item["questions"], new["queries"], strict=True):
            assert q["row"] == a["row"] and q["ink"] == a["ink"]
    return cases, actual
