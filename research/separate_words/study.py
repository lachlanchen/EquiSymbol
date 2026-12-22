"""Joint word reading under spatial exclusion."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "separate-words"
W = Path.home() / ".cache/equisymbol/separate-words"
R = Path("research/separate_words")
FORMAL = "research/formal/SeparateWords.lean"
STAGES = ("emit", "seal", "result", "recount")
PINS = {
    "evidence/stream-v1/separate-words/protocol.md": "176bb9fd2aa708433903ec8de190828c416ce00fa6783190147362e79a2fc2e6",
    "evidence/stream-v1/separate-words/theory.md": "e6b0c276f115b89e5eb31dfd697f13be38d1f4fef782e6406f9a0125e578e8ce",
    "evidence/stream-v1/separate-words/proof.json": "10db5188d58e4f0abaa1429f778305293da626e150096f79c7e790b9fb7da646",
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
    gpu = False
    if (not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")) or int(
        c.cost(start)["memory.max"]
    ) > (20 if gpu else 12) << 30:
        raise RuntimeError("Check CPU and RAM limits")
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
                c.M / "separate_words.py",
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
