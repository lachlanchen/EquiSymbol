"""Scope, independent file identities and bounds for the mark-only comparison."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.page_search import study as base

A = c.BASE / "glyph-page"
R = Path("research/glyph_page")
W = c.HOME / "glyph-page"
M = c.M / "fragment_page.py"
LEAN = Path("research/formal/FragmentPage.lean")
PLAN = "4e2902e2013d0c4cb0a923b99c8a7a010bb242f08c62603c3d5c6ab861f911d7"
PROOF = "1093bacb58ab32f102c3d882c6f43b914e66e723ba10d6b2eff6a45ac6658adc"
THEORY = "d24612c5f30b781e751e18bccd532782fbeef6f9dfc7b36bf3085cfd1d3a5c66"
PANEL = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
HISTORY = "d34271b31a96c3c191c6770880592f966e75f4f1b0c8944ce7c12d68585610e9"
INK = "08793bb3eb8a31e4e5740515ca3709392fd50e9d95c8a51549bdd5f5cf45ddc2"
FOLDER = W / "pictures"
WRITING = W / "outputs"
GRADES = W / "grades.jsonl.gz"


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if os.getenv("CUDA_VISIBLE_DEVICES", "") not in (("0",) if gpu else ("", "-1")):
        raise RuntimeError("Unexpected accelerator")
    if int(c.cost(start)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Unexpected memory limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private material")
    c.check(path("proof"), PROOF)
    c.check(A / "protocol.md", PLAN)
    c.check(A / "theory.md", THEORY)
    item = c.read(path("proof"), PROOF)["modules"][str(LEAN)]
    assert item["count"] == 9
    c.check(LEAN, item["source"])
    return start


def bind(*files):
    return c.common() | c.pins(
        [
            M,
            LEAN,
            path("proof"),
            A / "protocol.md",
            A / "theory.md",
            R / "study.py",
            R / "__init__.py",
            "equisymbol/glyph_page.py",
            "research/positioned/source.py",
            "models/glyph-stream/visual-quotation/layout.safetensors",
            base.R / "study.py",
            base.R / "write.py",
            old.R / "study.py",
            "research/reading_field/study.py",
            c.R / "prepare.py",
            *files,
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
    sig = c.save(
        path(name), dict(stage=name, bindings=bindings, cost=c.cost(start), **out)
    )
    print(name, sig, round(c.cost(start)["wall_s"], 3), flush=True)
