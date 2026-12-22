"""Authenticated calibration and independent bilingual evaluation."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "fallible-writing"
W = Path.home() / ".cache/equisymbol/fallible-writing"
R = Path("research/fallible_writing")
MODEL = Path("models/glyph-stream/fallible-writing")
FORMAL = "research/formal/FallibleWriting.lean"
STAGES = ("fit", "replay", "emit", "seal", "result", "recount")
PINS = {
    str(
        A / "protocol.md"
    ): "32c2ac34893718d8ae91b861b96d96e76658d2bc697d27eec21d0d6f9f17c5f6",
    str(
        A / "proof.json"
    ): "384bbfae42ff2bbe0db2d737518bccc9a259b4c8b6628ca4fe6ee0af5b6572bb",
    str(
        c.BASE / "glyph-reentry/recount.json"
    ): "67c7fe1910ff1da56aa8d877ace21faebcc0f35ba15f008238aa5854c26a480f",
    str(
        c.BASE / "bilingual-evidence/sources.json"
    ): "18cf5544db3bddc7a1485fce4f94bcd11f1aff61fdeda520c2663c2e33a1cc06",
}


def path(stage):
    if stage not in STAGES:
        raise KeyError(stage)
    return A / (stage + ".json")


def begin(stage):
    start = c.start()
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    if (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(start)["memory.max"]) > 8 << 30
    ):
        raise RuntimeError("Use one CPU and at most 8 GiB")
    proof = c.read(A / "proof.json", PINS[str(A / "proof.json")])
    assert proof["count"] == 14
    c.check(FORMAL, proof["modules"][FORMAL]["source"])
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private study storage")
    return start


def bind(*more):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                FORMAL,
                c.M / "fallible_writing.py",
                *more,
            ]
        )
    )


def read(stage, pin):
    if not pin:
        raise ValueError("Expected external release digest")
    meta = c.read(path(stage), pin)
    if meta["stage"] != stage or not PINS.items() <= meta["bindings"].items():
        raise ValueError("Wrong stage")
    c.verify(meta["bindings"])
    return meta, meta["bindings"] | {str(path(stage)): pin}


def publish(stage, start, h, **kwargs):
    c.verify(h)
    costs = c.cost(start)
    if (
        not PINS.items() <= h.items()
        or costs["wall_s"] >= 7200
        or int(costs["memory.swap.peak"])
    ):
        raise ArithmeticError("Bindings or cost limit")
    pin = c.save(path(stage), dict(stage=stage, cost=costs, bindings=h, **kwargs))
    path(stage).chmod(0o644)
    print(stage, pin, round(costs["wall_s"], 3), flush=True)
