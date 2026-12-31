"""Report-specific guards and fixed comparison budget."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

ROOT = Path("research/rolling_report")
BASE = c.BASE / "rolling-report"
WORK = c.HOME / "rolling-report"
RELEASE = c.HOME / "convfinqa/data.zip"
SRC_REV = "cf3eed2d5984960bf06bb8145bcea5e80b0222a6"
SOURCE = "d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a"
RULE = "8c66dfeb9c62302e4b5de0cb7250c7b623b279b5ba3e857c0b286a1cddf12b0a"
TRAIN = "c100932b73f3237f0474cbb6baa04e1662050cba948791f2e3a5d496b78e0b50"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FACE = "ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280"
SEED = 20270102
EPOCHS = 24
TRAIN_SEED = 27102
BATCH = 128
WINDOW = 4
ARM = ("writer", "current", "context")
STOCK = ("current", "context")
CAMERA = Path("equisymbol/amount_eye.py")
READER = Path("equisymbol/rolling_report.py")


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


def holds(arm):
    if arm not in STOCK:
        raise ValueError("Unknown predictor")
    return WORK / (arm + ".safetensors")


def ledger(name):
    return WORK / (name + ".jsonl.gz")


PAGES = WORK / "prints.zip"
