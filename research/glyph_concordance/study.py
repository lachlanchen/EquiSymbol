"""Registered cohort and custody of the page-note experiment."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.page_search import study as base
from research.page_centering import study as centered

A = c.BASE / "glyph-concordance"
R = Path("research/glyph_concordance")
W = c.HOME / "glyph-concordance"
M = c.M / "glyph_concordance.py"
LEAN = Path("research/formal/GlyphConcordance.lean")
PLAN = "3e5702ae0946cb0b4d4a78f4f118ca9a44abaa0015541cf9ea44161a48ccdfb4"
PROOF = "9f8a348277ffff699249b313e9303608f7037b453f65763de391e9b955fbdd16"
THEORY = "d6dc6c94d97382c1a018392f9f5f2151af99e3b01cf90b32a779acfb2e3fc86e"
PANEL = "c9a99571887c4a4be68da716c76b7797dd1f81a8a7f9843e2876b152e90c27d6"
HISTORY = "cfcad02a7ce257e9a955faffb4f17b7a3ee999d854c523ad9174122831a45f63"
RANK = W / "ranks.jsonl.gz"
GRADES = W / "grades.jsonl.gz"
WRITING = W / "answers"
GLYPHS = W / "glyphs.jsonl.gz"
NOTES = W / "notes"
FAMILIES = base.FAMILIES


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
    assert item["count"] == 8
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
            centered.R / "study.py",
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
