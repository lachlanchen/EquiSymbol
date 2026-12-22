"""Physical decision from sealed spatial fields."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "surface-decision"
W = Path.home() / ".cache/equisymbol/surface-decision"
R = Path("research/surface_decision")
FORMAL = "research/formal/SurfaceDecision.lean"
STAGES = ("emit", "seal", "timing", "result", "recount", "service")
PINS = {
    str(
        A / "protocol.md"
    ): "c56b76a40b372749759ec5e675397fe9c4d9817e2e99f9c3f3e7b655d71ad9ea",
    str(
        A / "proof.json"
    ): "9bedc6dbfae2e37425ae884de3114c9345dde8ba87a46dd30935ce0dd3e4fb8a",
    str(
        c.BASE / "conditional-ink/fit.json"
    ): "2641fb1c1feff6c002994cc4d52964d968e3d9cacbc0d398e280166b9f69f00d",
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
        or int(c.cost(start)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("Use one CPU and at most 12 GiB")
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
                c.M / "surface_decision.py",
                R / "native.py",
                R / "compare.cc",
                R / "sweep.cc",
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
