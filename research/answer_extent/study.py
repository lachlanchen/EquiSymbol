"""Conditions for one fixed print comparison."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.twin_print import study as base

A = c.BASE / "answer-extent"
W = c.HOME / "answer-extent"
R = Path("research/answer_extent")
NETWORK = c.M / "answer_extent.py"
WEIGHTS = W / "reader.safetensors"
PLAN = "13c3865ce50d5c2c047315f969e7c907b5eae5131062dbccc0c4bc6f023492ac"
METHOD = "116e13425d5575db2973a3dfbd8b3add646a0ab85c1492d6e2ca35f358c6cfd2"
SEED = 1200485
MODES = ("complete", "visible", "alone", "own", "exchanged")
FITTING = 649 * 4
PANEL = 4 * 96 + 192
N = FITTING + PANEL
STEPS = 325
RANK = 8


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
