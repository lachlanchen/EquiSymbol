"""Never open references. Carry one row of ink between questions."""

from pathlib import Path
import os
import sys

from research.visual_dialogue import common as c
from research.turn_memory import study as tm

PLAN = "2cc77a85d396e0390c9240f33387759cb0d91ea777f7b29139b57f9dd76ef94e"
MOTION = "e7d9db406f2a5c76c2fa0aa24890820449b8c7d8758b294f7c01f69758d6b12e"
SENSITIVITY = "abda182056e45f8e16e2941fbf20063ebaeef5137e82ee1fe7742d388a0ac5d2"
D = "visual-memory"
R = Path("research/visual_memory")
A = c.BASE / D
W = c.HOME / D
E = Path("equisymbol")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *files):
    tick = c.start()
    assert int(c.cost(tick)["memory.max"]) <= 8 << 30
    assert not path(stage).exists() and sys.flags.optimize == 0
    assert c.sha(A / "protocol.md") == PLAN and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ) in ("-1", "")
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    return tick, c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            "research/visual_dialogue/common.py",
            tm.R / "study.py",
            tm.R / "seal.py",
            tm.R / "emit.py",
            tm.path("read-motion"),
            E / "turn_reader.py",
            E / "turn_attention.py",
            E / "window_reader.py",
            E / "focus_strip.py",
            "research/formal/VisualMemory.lean",
            A / "kernel.json",
            "tests/test_focus_strip.py",
            *files,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, tick, bindings, **fields):
    c.verify(bindings)
    cost = c.cost(tick)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(path(stage), dict(stage=stage, bindings=bindings, cost=cost, **fields))
    read(stage, pin)
    print(stage, pin, flush=True)
