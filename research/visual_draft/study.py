"""Frozen sources for the visual draft experiment. The raw pictures stay on this device."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.unread_print import study as up

ROOT = Path("research/visual_draft")
BASE = c.BASE / "visual-draft"
WORK = c.HOME / "visual-draft"
RULE = "f3631ae6824040d3662b56ff51b9fdf0adf60310019107f08ed8d3455a6cef2d"
MEDIA = "f4743eddf0e055f68f11ba49096e9cd889d26431cef408db3a1196ff74f31748"
PRIOR = "988cc24626251149ff3b67d162c6aeb5747a4d11ca2aa40957198b511a488b0e"
OLD = "3a07311329fd682042b33e617e5dcf56e17115e236805411d3cf6948e4d5ec30"
EYE = "1bb68b095dd70948de163d0c0079999d9363963518c7dceefd83d1da5f17d16e"
CODE = Path("equisymbol/draft_reader.py")
TYPES = ("marks", "both", "displaced")
SEED = 20270101


def file(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    doc = c.read(file(stage), pin)
    c.verify(doc["bindings"])
    assert doc["stage"] == stage and doc["bindings"][str(BASE / "protocol.md")] == RULE
    return doc


def begin(stage, *more):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 20 << 30 and not file(stage).exists()
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        WORK.stat().st_uid == os.getuid()
        and not WORK.is_symlink()
        and not WORK.stat().st_mode & 0o077
    )
    return t, c.pins(
        [
            c.check(BASE / "protocol.md", RULE),
            ROOT / "__init__.py",
            ROOT / "study.py",
            "research/visual_dialogue/common.py",
            *more,
        ]
    )


def end(stage, t, b, **extras):
    c.verify(b)
    data = c.cost(t)
    assert int(data["memory.swap.peak"]) == 0
    private = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    if private > 3 << 30:
        raise MemoryError("Private output budget")
    pin = c.save(
        file(stage),
        dict(stage=stage, cost=data, accounted_bytes=private, bindings=b, **extras),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def cases():
    from research.unread_print import media

    rows, raw = media.inputs(MEDIA)
    assert len(rows) == 392 and sum(r["screen"] for r in rows) == 232
    return rows, raw


def assign(rows):
    for i, r in enumerate(rows):
        if r["screen"]:
            yield i, "q", r["q"]
            yield i, "page", r["page"]


def jobs(rows, kind):
    for i, row in enumerate(rows):
        if kind == "8b":
            yield i, "general", i
            yield i, "switch", i
        if row["screen"]:
            for method in TYPES:
                j = up.donor(rows, i) if method == "displaced" else i
                assert j is not None and (method != "displaced" or j != i)
                yield i, method, j


def lines(key):
    return WORK / (key + ".jsonl.gz")


def streams(key):
    return WORK / (key + ".zip")


def saved(key, pin):
    doc = read(key, pin)
    c.check(streams(key), doc["streams"])
    items = list(c.consume(lines(key), doc["records"]))
    assert len(items) == doc["n"]
    return doc, items
