"""Evidence and timing common to the portable reader comparison."""

import sys
import os
from pathlib import Path
from research.visual_dialogue import common as c

NAME = "direct-reader"
PLAN = "9c3ae391ca5877b5e8783bcb89f8c4fba12f9a5f6657b345a4433b186f224c44"
R = Path("research/direct_reader")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
MODEL = E / "direct_reader.py"
GROUPS = {"english": "turn-memory", "cited": "marked-evidence"}
REPOSITORY = Path.cwd()


def path(k):
    return A / (k + ".json")


def begin(stage, *deps):
    t = c.start()
    assert not path(stage).exists() and c.sha(A / "protocol.md") == PLAN
    assert sys.flags.optimize == 0 and os.environ.get("CUDA_VISIBLE_DEVICES", "") in (
        "-1",
        "",
    )
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    return t, c.pins(
        [
            R / "study.py",
            MODEL,
            R / "__init__.py",
            A / "protocol.md",
            "research/visual_dialogue/common.py",
            *deps,
        ]
    )


def read(stage, pin):
    doc = c.read(path(stage), pin)
    c.verify(doc["bindings"])
    assert doc["bindings"][str(A / "protocol.md")] == PLAN and doc["stage"] == stage
    return doc


def finish(stage, t, b, **record):
    assert not path(stage).exists()
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **record))
    read(stage, pin)
    print(stage, pin, flush=True)
