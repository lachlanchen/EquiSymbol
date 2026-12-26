"""Conditions for one fixed print comparison."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.twin_print import study as base

A = c.BASE / "second-look"
W = c.HOME / "second-look"
R = Path("research/second_look")
NETWORK = c.M / "change_field.py"
WEIGHTS = Path("models/glyph-stream/second-look/field.safetensors")
PLAN = "f67cc7f8e858c5037d92915bc82847c4904e5f417aa4b03bdc0af8dd1356e70d"
METHOD = "0d7e60f61d02dedb0b88841dd3907fe8252992f29aa681ae898981f9cf240962"
SEED = 1200484
MODES = ("full", "last", "predicted")


def path(key):
    return A / (key + ".json")


def bind(*files):
    return base.bind(
        R / "__init__.py",
        R / "study.py",
        A / "protocol.md",
        A / "method.md",
        NETWORK,
        *files,
    )


def begin(key, gpu=False):
    tick = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PLAN)
    c.check(A / "method.md", METHOD)
    if path(key).exists():
        raise FileExistsError(path(key))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private reader records required")
    return tick


def read(key, pin):
    if not pin:
        raise ValueError("Need an external receipt")
    row = c.read(path(key), pin)
    assert row["stage"] == key and row["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(row["bindings"])
    return row


def publish(name, tick, bound, **extra):
    c.verify(bound)
    token = c.save(
        path(name), dict(stage=name, cost=c.cost(tick), bindings=bound, **extra)
    )
    print(name, token, round(c.cost(tick)["wall_s"], 3), flush=True)
