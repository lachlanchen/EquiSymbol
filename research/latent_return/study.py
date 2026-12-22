"""Learning from privileged answer images."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "latent-return"
W = Path.home() / ".cache/equisymbol/latent-return"
R = Path("research/latent_return")
FORMAL = "research/formal/LatentReturn.lean"
STAGES = ("observe", "fit", "emit", "seal", "result", "recount", "service")
PINS = {
    "evidence/stream-v1/latent-return/protocol.md": "d405406fc6f12d88c44d5560475a2ca4e4ed0052a22b2abe0692670dc47823c7",
    "evidence/stream-v1/latent-return/method.md": "8ac139578ba03fa77235134e2715af41b18a5f5074570881d542bfa7effafd4a",
    "evidence/stream-v1/latent-return/theory.md": "814e98f231c8dbc494832928a1d7644b41a402e16e81fc2a3c71c3d1cb306335",
    "evidence/stream-v1/latent-return/proof.json": "762dfd8e815b71fbe75bd10afe697ad2bf9369b4297af81c707273d76be2f2d1",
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
    gpu = stage in ("observe", "fit", "emit")
    if (not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")) or int(
        c.cost(start)["memory.max"]
    ) > (20 if gpu else 12) << 30:
        raise RuntimeError("Check CPU and RAM limits")
    proof = c.read(A / "proof.json", PINS[str(A / "proof.json")])
    assert proof["count"] == 22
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
                c.M / "latent_return.py",
                c.M / "surround_reading.py",
                c.M / "word_binding.py",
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
        or costs["wall_s"] >= 7200
        or int(costs["memory.swap.peak"])
    ):
        raise ArithmeticError("Bindings or cost limit")
    pin = c.save(path(stage), dict(stage=stage, cost=costs, bindings=h, **kwargs))
    path(stage).chmod(0o644)
    print(stage, pin, round(costs["wall_s"], 3), flush=True)
