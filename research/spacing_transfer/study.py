"""One article schedule, four readers, two printings and a reversible switch."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.twin_print import study as base

A = c.BASE / "spacing-transfer"
R = Path("research/spacing_transfer")
W = c.HOME / "spacing-transfer"
FOLDER = W / "inputs"
PROTOCOL = "e7a9a03f27e85c1c3e923711e62caa017a58726b6f5315c9035a01c26e257795"
ARMS = ("original", *base.ARMS)
PLANS = ("original-raw", *(k + "-flow" for k in ARMS))
N = 384


def path(name):
    return A / (name + ".json")


def begin(stage, gpu=False):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PROTOCOL)
    if path(stage).exists():
        raise FileExistsError(stage)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Need private output")
    return tick


def bind(*files):
    return base.bind(A / "protocol.md", R / "__init__.py", R / "study.py", *files)


def read(stage, pin):
    if not pin:
        raise ValueError("Supply an external receipt")
    info = c.read(path(stage), pin)
    assert (
        info["stage"] == stage and info["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(info["bindings"])
    return info


def publish(name, tick, b, **values):
    c.verify(b)
    pin = c.save(path(name), dict(stage=name, bindings=b, cost=c.cost(tick), **values))
    print(name, pin, round(c.cost(tick)["wall_s"], 3), flush=True)
