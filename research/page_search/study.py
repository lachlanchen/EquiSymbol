"""Evidence ledger for visual page search. A single bounded job per stage."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from equisymbol.visual_dialogue import page_search as api

A = c.BASE / "page-search"
R = Path("research/page_search")
W = c.HOME / "page-search"
M = c.M / "page_search.py"
LEAN = Path("research/formal/PageSearch.lean")
PLAN = "aa5817b968c50fe3d75926156a7da2f5e79573d7af9f1755e234eeb0d73a6803"
THEORY = "5a0f3413a4f626e356c38b1d3554cf39df1bde5a72b3c82e7bf08f4fbfc5f355"
PROOF = "74bbad7a0b2e91867d529d581f0b2af9ff7f18f8186117edaeb92943cc6e3862"
FAMILIES = ("en", "zh", "book")
READERS = ("packed", "dense", "direct", "initial", "other")
WEIGHTS = api.MODEL / "alphabet.safetensors"


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if os.getenv("CUDA_VISIBLE_DEVICES", "") not in (("0",) if gpu else ("", "-1")):
        raise RuntimeError("Unexpected accelerator assignment")
    if int(c.cost(start)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Unexpected memory limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private storage only")
    c.check(A / "protocol.md", PLAN)
    c.check(A / "theory.md", THEORY)
    proof = c.read(A / "proof.json", PROOF)["modules"][str(LEAN)]
    assert proof["count"] == 8
    c.check(LEAN, proof["source"])
    return start


def bind(*more):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            A / "proof.json",
            A / "theory.md",
            LEAN,
            M,
            R / "__init__.py",
            R / "study.py",
            old.R / "study.py",
            c.R / "prepare.py",
            "research/reading_field/study.py",
            *more,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("External SHA required")
    result = c.read(path(name), pin)
    assert (
        result["stage"] == name and result["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(result["bindings"])
    return result


def publish(name, start, bindings, **out):
    c.verify(bindings)
    digest = c.save(
        path(name), dict(stage=name, bindings=bindings, cost=c.cost(start), **out)
    )
    print(name, digest, round(c.cost(start)["wall_s"], 3), flush=True)
