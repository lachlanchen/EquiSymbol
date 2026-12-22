"""Learning the expected value of physical answers."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "accepted-ink"
W = Path.home() / ".cache/equisymbol/accepted-ink"
R = Path("research/accepted_ink")
FORMAL = "research/formal/AcceptedInk.lean"
STAGES = ("observe", "targets", "fit", "emit", "seal", "result", "recount", "service")
PINS = {
    "evidence/stream-v1/accepted-ink/protocol.md": "126778a88d2038c47a80a1b4ee182148f8442ae98f1595e0b626132a9c4ad694",
    "evidence/stream-v1/accepted-ink/method.md": "7cafc6375041b28722d455ff0158dd024ede8c049c3f0d9a38d4f8c49003a600",
    "evidence/stream-v1/accepted-ink/theory.md": "5dba044c1664ed62e81c54d8f11de5c8a293dbdad26f7548823e6b101b9223d7",
    "evidence/stream-v1/accepted-ink/proof.json": "4bf9041ac7f4aa77fb98fa59960ee7b56927ac28f84c70fb987187c18436cc49",
    "evidence/stream-v1/conditional-ink/fit.json": "2641fb1c1feff6c002994cc4d52964d968e3d9cacbc0d398e280166b9f69f00d",
    "evidence/stream-v1/conditional-ink/material.json": "b10efd6a20a7108e1bb6510d1213c15a4f5048ef83482027e8911a2cc48b8264",
    "evidence/stream-v1/bilingual-evidence/sources.json": "18cf5544db3bddc7a1485fce4f94bcd11f1aff61fdeda520c2663c2e33a1cc06",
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
    gpu = stage in ("observe", "fit")
    if (not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")) or int(
        c.cost(start)["memory.max"]
    ) > (20 if gpu else 12) << 30:
        raise RuntimeError("Check CPU and RAM limits")
    proof = c.read(A / "proof.json", PINS[str(A / "proof.json")])
    assert proof["count"] == 20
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
                c.M / "accepted_ink.py",
                c.M / "conditional_ink.py",
                c.M / "conditional_map.py",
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
        or costs["wall_s"] >= (3600 if stage in ("observe", "fit") else 7200)
        or int(costs["memory.swap.peak"])
    ):
        raise ArithmeticError("Bindings or cost limit")
    pin = c.save(path(stage), dict(stage=stage, cost=costs, bindings=h, **kwargs))
    path(stage).chmod(0o644)
    print(stage, pin, round(costs["wall_s"], 3), flush=True)
