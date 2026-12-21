"""Independent evidence for the four-way diagram task."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_prediction import study as h
from . import edition

OUTPUT = c.BASE / "diagram-coupling"
CODE = Path("research/diagram_coupling")
PRIVATE = edition.ROOT / "evidence"
ROSTER = PRIVATE / "inputs.jsonl.gz"
PANEL = PRIVATE / "inputs.zip"
PLAN = "6478b6c6e8bed7488e56426abddd8717d35d2219b595c16e9d0b1a6bdea622af"
THREE = "d29de7386b286740d188d210d77e6d639cecac1dbee99f7bc26382f4eb55b89b"
N = 3088
SEED = 1200414
ARMS = h.ARMS


def path(stage):
    return OUTPUT / (stage + ".json")


def begin(stage, *, gpu=False):
    start = c.start()
    if int(c.cost(start)["memory.max"]) > (20 if gpu else 8) << 30:
        raise ValueError("Resource ceiling")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.check(OUTPUT / "protocol.md", PLAN)
    c.check(OUTPUT / "three.md", THREE)
    c.check(edition.EDITION, edition.PIN)
    return start


def bind(*files):
    return {
        **c.common(),
        **c.pins(
            [
                CODE / "__init__.py",
                CODE / "study.py",
                CODE / "edition.py",
                edition.EDITION,
                OUTPUT / "protocol.md",
                OUTPUT / "three.md",
                c.M / "diagram_coupling.py",
                c.M / "diagram_three.py",
                c.M / "reading.py",
                c.M / "reading_field.py",
                c.M / "surface.py",
                "research/reading_field/fetch.py",
                h.R / "study.py",
                *files,
            ]
        ),
    }


def publish(stage, start, bindings, **data):
    c.verify(bindings)
    sha = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(start), **data)
    )
    print(stage, sha, round(c.cost(start)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Supply the saved digest")
    obj = c.read(path(stage), pin)
    if (
        obj["stage"] != stage
        or obj["bindings"].get(str(OUTPUT / "protocol.md")) != PLAN
        or obj["bindings"].get(str(OUTPUT / "three.md")) != THREE
    ):
        raise ValueError("Different measurement")
    c.verify(obj["bindings"])
    return obj
