"""Signed material for measuring a local choice between two visual readers."""

from collections import Counter
from itertools import permutations
from pathlib import Path
import os
import json
import numpy as np
from research.visual_dialogue import common as c

RULE = "3a6d2e1baf0270c483babe7db2caeeb9ed0e74bfcfe7c5bafc4d32d93ee05184"
GP = "6035fd991ad8bb0b3a957c7cd2f45734371b8614b29f74d0c5bde1f76906ba45"
TW = "a1668942c08828ea539ce3abc4f95eb901b1bf9762268c38c29164d81b33c211"
DV = "2730d05fb3362aaf765c6f0a2dfdc7b7263df7b9a3536f867678ebb3c16c7b10"
OP = "2b2d5a180b403bca5bcff0d0ec975bf0b302cd4fd5146c1ed85d0fd9f7fc30a1"
CHOICE = "606c84a9cdb188e79a9815fc1a1c31568c73a048204ea950c600d0fe2b2fc89a"
ROOT = Path("research/reading_switch")
BASE = c.BASE / "reading-switch"
WORK = c.HOME / "reading-switch"
ARMS = ("native", "general", "switch")
GROUPS = {"screens": 384, "printed": 256, "forms": 256, "other": 160}
SEED = 30270214
N = sum(GROUPS.values())
BATCH = 22
TABLE = "calls.jsonl.gz"
CARDS = "marks.zip"
OUT = "outputs.jsonl.gz"
GRADES = "grades.jsonl.gz"


def sign(x):
    return c.digest(
        json.dumps(
            x,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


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
    private = sum(p.stat().st_size for p in WORK.iterdir() if p.is_file())
    if private > 6 << 30:
        raise MemoryError("Private output budget")
    pin = c.save(
        file(stage),
        dict(stage=stage, cost=data, accounted_bytes=private, bindings=b, **extras),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def addresses(rows):
    return [
        dict(
            index=i,
            **{
                k: r[k]
                for k in (
                    "family",
                    "group",
                    "unit",
                    "id",
                    "part",
                    "slot",
                    "view",
                    "page",
                    "pictured",
                )
            },
            query=c.digest(r["question"]),
        )
        for i, r in enumerate(rows)
    ]


def check(items):
    assert len(items) == N and Counter(r["family"] for r in items) == GROUPS
    for family, n in GROUPS.items():
        block = [r for r in items if r["family"] == family]
        assert len({r["unit"] for r in block}) == (192 if family == "screens" else n)
        assert all(r["pictured"] == (family == "screens") for r in block)
    assert (
        len({(r["family"], r["unit"], r["page"], r["slot"], r["view"]) for r in items})
        == N
    )


def blocks():
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(N).tolist()
    turns = list(permutations(ARMS))
    assert N % (len(turns) * BATCH) == 0
    for k in range(N // BATCH):
        yield k, turns[k % len(turns)], order[k * BATCH : (k + 1) * BATCH]


def observed_source():
    """Authenticate the source freeze against its own version of the old UI client."""
    import subprocess
    from research.observed_pages import study as op

    item = c.read(op.path("reserve"), OP)
    rest = dict(item["bindings"])
    expected = rest.pop("ilm_client.py")
    blob = subprocess.check_output(
        [
            "git",
            "cat-file",
            "blob",
            "16383b920746f9acf4e7275f046e858aa6c7560e:ilm_client.py",
        ]
    )
    if c.digest(blob) != expected:
        raise ValueError("Different historical observation client")
    c.verify(rest)
    assert item["stage"] == "reserve" and rest[str(op.A / "protocol.md")] == op.PLAN
    return item
