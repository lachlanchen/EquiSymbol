"""Private, externally authenticated staging for the two evidence studies."""

from __future__ import annotations

import os
from pathlib import Path

from research.visual_dialogue import common as c

A = c.BASE / "bilingual-evidence"
R = Path("research/bilingual_evidence")
W = Path.home() / ".cache/equisymbol/bilingual-evidence"
IN = W / "release"
N = 4525
TRAIN = 19362
PLAN = "bc2b85075c5a39a93c83fdc3d18a62ca6e63dc49f1a28c8b0dc9e6abe853d42f"
EDITION = "c75eb471807ef957cd007096c5bcca1e49f97f68c3193dfeaa65a7cf03adb1bf"
PROPOSAL = "86b2e47be06a21d3402cd8c2d879f1aa04a846e5c031a99a12ea5002b23af491"
POP = "cdc94ccabc549794dae2963dcd17193ee7155f8eebd219bf50cc3d3a93cb82a6"
SMALL = "9e112282c01ae3dd13cc9881edb081b2dd3325e3b46e6750853ac2d9ea4b5b99"
PINS = {
    str(A / "protocol.md"): PLAN,
    str(A / "edition.md"): EDITION,
    str(c.BASE / "conditional-ink/protocol.md"): PROPOSAL,
    str(c.BASE / "visual-reconsideration/population.json"): POP,
    str(c.BASE / "word-binding/source.json"): SMALL,
}
STAGES = ("sources", "write", "match", "small", "seal", "result", "recount")
PRIVATE = {"test": "questions.jsonl.gz", "train": "training.jsonl.gz"}


def private():
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    for p in (W, IN):
        if p.is_symlink() or p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o077:
            raise PermissionError("Keep the dataset in private storage")


def path(stage):
    if stage not in STAGES:
        raise KeyError(stage)
    return A / (stage + ".json")


def begin(stage, gpu=False):
    t = c.start()
    if path(stage).exists():
        raise FileExistsError(stage)
    private()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(t)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("One CPU only")
    c.verify(PINS)
    return t


def bind(*more):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                R / "source.py",
                R / "edition.py",
                c.M / "ink.py",
                c.M / "reading.py",
                *more,
            ]
        )
    )


def publish(stage, t, b, **kwargs):
    c.verify(b)
    cost = c.cost(t)
    assert cost["wall_s"] < (21600 if stage in ("write", "match", "small") else 7200)
    assert not int(cost["memory.swap.peak"])
    pin = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **kwargs))
    path(stage).chmod(0o644)
    print(stage, pin, round(cost["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Supply the external release digest")
    doc = c.read(path(stage), pin)
    if doc["stage"] != stage or not PINS.items() <= doc["bindings"].items():
        raise ValueError("Unknown release")
    c.verify(doc["bindings"])
    return doc, doc["bindings"] | {str(path(stage)): pin}
