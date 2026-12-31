"""The earlier comparison supplies source addresses, fixed controls and strata."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

RULE = "325cb937d2ba8bd2e7881fd7cba382e470aababd7cb958a700c1b4a335dd3701"
LAYOUT = "fbecb8062de4fcd24f0b07dc3193a3d67a0c8d9b994e8d779cc350f1bf7cb015"
SOURCE = "8edf0b9cec297f991110ea4c6146ee8a6474109a03cbfe0d892b42c887cf5d07"
PAST = "ee71d6dbd613d5ed544201af6cb8da75f44454fb8e7f3661765bb4d0990b45a5"
SCORES = "5d66dfb6fa7aba8abc3de1169cf0f494a4c119c7e5b7d391740e5f1b05cc36ff"
ROOT = Path("research/ink_choice")
BASE = c.BASE / "ink-choice"
WORK = c.HOME / "ink-choice"
NET = "equisymbol/ink_choice.py"
FIXED = "equisymbol/reading_switch.py"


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
