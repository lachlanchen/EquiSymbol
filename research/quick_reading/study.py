"""Provenance for the deferred visual reader."""

import os
from pathlib import Path
from research.screen_energy import study as old
from research.visual_dialogue import common as c

R = Path("research/quick_reading")
A = c.BASE / "quick-reading"
W = c.HOME / "quick-reading"
PLAN = "41d469e98bcee5b76cef96531e056d536defe1b3c5521971e94799e0e375a5e4"
REFERENCE = "fb7f66775f0423197ae00b2eba62ae07ddbed83cc396342e279753cd76bcd359"
METHODS = ("eager", "deferred", "indexed")
VIEWS = ("intact", "other")
SEED = 30270130


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert not (A / (stage + ".json")).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.stat().st_mode & 0o077 == 0
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
    )
    return t, c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            R / "measure.py",
            R / "result.py",
            "research/visual_dialogue/common.py",
            "research/screen_energy/study.py",
            "equisymbol/quick_reading.py",
            "tests/test_quick_reading.py",
            c.check(A / "protocol.md", PLAN),
            c.check(old.path("lines"), REFERENCE),
            *more,
        ]
    )


def read(name, pin):
    doc = c.read(A / (name + ".json"), pin)
    assert doc["bindings"][str(A / "protocol.md")] == PLAN and doc["stage"] == name
    c.verify(doc["bindings"])
    return doc


def finish(stage, t, b, **parts):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        A / (stage + ".json"), dict(stage=stage, cost=cost, bindings=b, **parts)
    )
    read(stage, out)
    print(stage, out, flush=True)
