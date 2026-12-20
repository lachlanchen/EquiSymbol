"""Common addresses for the locked reader and its alignment observer."""

from pathlib import Path
import re

from research.follow_ink import study as f
from research.visual_quote import study as old

__all__ = (
    "old",
    "f",
    "c",
    "PLAN",
    "PREFIX",
    "WRITE",
    "PROJECT",
    "ARMS",
    "E",
    "R",
    "W",
    "M",
    "FIT",
    "start",
    "seal",
    "receipt",
)
from research.visual_dialogue import common as c

PLAN = "51de12f87788d146e1949dd587dcdd54cf04c11ea2bf38ea2917de2d36ba6bf3"
PREFIX = "296dcf98586fcb71ef6da68f873788cc26d871f36fb2980102d7114658831485"
WRITE = "3f0f6ee681d1b9932829523d297c602a73425bf59a87da7eb77a5caad2e35e35"
PROJECT = "d1652faf4f215d6e3575955e04e871763fc68ea53d51593b8770758e0c17c8e6"
ARMS = ("before", "address", "across")
E = c.BASE / "written-evidence"
W = c.HOME / "written-evidence"
R = Path("research/written_evidence")
M = f.M
FIT = Path("models/glyph-stream/follow-ink")


def start(name, mem=8):
    c.check(E / "protocol.md", PLAN)
    tick = f.start("aligned-" + name, budget=mem)
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def seal(name, tick, files, **kwargs):
    path = E / (name + ".json")
    src = [
        E / "protocol.md",
        R / "study.py",
        M / "written_evidence.py",
        M / "visual_quote.py",
        *files,
    ]
    result = dict(**kwargs, cost=c.cost(tick), bindings=c.pins(src))
    c.save(path, result)
    print("sealed", name, c.sha(path), round(result["cost"]["wall_s"], 2), flush=True)


def receipt(name, pin):
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Missing external SHA")
    data = c.read(E / (name + ".json"), pin)
    c.verify(data["bindings"])
    return data
