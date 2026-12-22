"""Admission and source bindings shared by the visual class comparison."""

import os
from pathlib import Path
import cv2
import torch
from research.visual_dialogue import common as c
from research.visual_quotation import study as old

SEED = 1200468
R = Path("research/visual_binding")
A = c.BASE / "visual-binding"
W = Path.home() / ".cache/equisymbol/visual-binding"
MODEL = Path("models/glyph-stream/visual-binding")
OUT = MODEL / "population.safetensors"
METHOD = "d8c000e0e59cd6c5e1e7bb3e03f11e50825b594ac638277a31a236be5901e2b9"
PINS = {
    str(
        A / "protocol.md"
    ): "e92f8a788eaf87043a4f022ef23cf4ac0fb50d4d9d13f112abfffa34184dfc09",
    str(A / "method.md"): METHOD,
    str(
        A / "proof.json"
    ): "3f1e2f68cf05ed0080d28f6d4d91f0dff122b4b85ef79e0bb69790e1694b571d",
    str(
        old.A / "titles.json"
    ): "4299a5fbfed90d1e40446f4f458eae018ff9bd9d5ff92b3dc4b5c1022bba247a",
}
STAGES = ("trial", "fit", "emit", "seal", "result", "recount", "service")


def path(stage):
    if stage not in STAGES:
        raise ValueError("Unknown phase")
    return A / (stage + ".json")


def begin(stage):
    os.umask(0o077)
    t = c.start()
    if path(stage).exists():
        raise FileExistsError(path(stage))
    if int(c.cost(t)["memory.max"]) > 16 << 30:
        raise ValueError("Use the host ceiling")
    c.verify(PINS)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    return t


def read(stage, pin):
    if not isinstance(pin, str) or len(pin) != 64:
        raise ValueError("Supply a file digest")
    x = c.read(path(stage), pin)
    assert x["stage"] == stage and PINS.items() <= x["bindings"].items()
    c.verify(x["bindings"])
    return x, x["bindings"] | {str(path(stage)): pin}


def bind(*files):
    return PINS | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            c.M / "visual_subject.py",
            c.M / "visual_binding.py",
            c.M / "visual_quotation.py",
            c.R / "common.py",
            *files,
        ]
    )


def end(stage, t, b, **kw):
    c.verify(b)
    assert PINS.items() <= b.items()
    record = c.cost(t)
    digest = c.save(path(stage), dict(stage=stage, bindings=b, cost=record, **kw))
    print(stage, digest, round(record["wall_s"], 3), flush=True)
