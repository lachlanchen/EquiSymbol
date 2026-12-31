"""Sealed documents and model inputs. Public evidence is aggregate only."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

RULE = "c8d67cf6f2237531728c6454cc2347026cb59fe1702ea304dc79c87dc60efe5e"
WEIGHTS = "984e3028a779db3a73458d0c43e2a74a95eb59bc390bedbef0c1d73dcff06db8"
FIRST = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"
EARLY = "0d24866d7a592469d5dd23f36bf7fff44577b7724f8ed7709ed368d7be7ff3a3"
SCANS = "2b2d5a180b403bca5bcff0d0ec975bf0b302cd4fd5146c1ed85d0fd9f7fc30a1"
ROOT = Path("research/unread_print")
BASE = c.BASE / "unread-print"
WORK = c.HOME / "unread-print"
CP = Path("research/reading_confirmation")
SEED = 30270218
WORDS = "questions.jsonl.gz"
REFERENCES = "answers.jsonl.gz"
ADDRESS = "addresses.jsonl.gz"
IMAGES = "pictures.zip"
ITEMS = "returned.jsonl.gz"
MARKS = "streams.zip"
GRADE = "grades.jsonl.gz"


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
    assert int(c.cost(t)["memory.max"]) <= 16 << 30 and not file(stage).exists()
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
    if private > 4 << 30:
        raise MemoryError("Private output budget")
    pin = c.save(
        file(stage),
        dict(stage=stage, cost=data, accounted_bytes=private, bindings=b, **extras),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def next_stage(stage, step, pin, *paths):
    return begin(stage, *paths, c.check(file(step), pin))


def enroll(key):
    return c.digest("unread-print/1/" + key)


def donor(rows, i):
    k = rows[i]
    same = [a for a, x in enumerate(rows) if x["group"] == k["group"]]
    start = same.index(i)
    options = same[start + 1 :] + same[:start]
    if not options:
        return None
    if k["screen"]:
        other = [a for a in options if rows[a]["dark_ink"] == k["dark_ink"]]
        if other:
            return other[0]
    return options[0]


def plan(rows):
    for i, r in enumerate(rows):
        for method in ("native", "general", "switch"):
            yield i, method, "original", r["page"], r["q"]
        if r["screen"]:
            yield i, "switch", "reversed", r["reverse"], r["rq"]
        j = donor(rows, i)
        if j is not None:
            yield i, "switch", "exchanged", rows[j]["page"], r["q"]
