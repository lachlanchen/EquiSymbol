"""Registered input and reference boundaries for print localisation."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.answer_region import study as old
from . import fetch as f

A, W, R, M = f.A, f.W, f.R, c.M
D = Path("models/glyph-stream/printed-address")
PINS = {
    str(A / "protocol.md"): f.PLAN,
    str(
        A / "proof.json"
    ): "fc3dbd4b2a94c80d6013cdc40c19d797305803eec57afae4987bbafcbf9b9b73",
    str(
        A / "method.md"
    ): "6ecf85b30c46913cd75d2377b797157a06fd517fdd6b22521d1f17448a6498c9",
}
PHOTO = "e5f97b39568fe81e50dfa99addefe36fc54b98c71f78c16ef5efe0de80bfb1a1"
INK = "50a78febd052017cf887d1a77949440996110cee3c16d6a888d16a6ea828b54e"
WEIGHTS = ("distribution", "absolute", "patch")
VIEWS = ("intact", "exchanged")
MODELS = WEIGHTS + ("vizwiz", "peak", "absolute_peak", "constant", "whole")
SEED = 1200436


def path(stage):
    if stage not in (
        "source",
        "record",
        "fit",
        "emit",
        "seal",
        "result",
        "recount",
        "product",
    ):
        raise ValueError(stage)
    return A / (stage + ".json")


def weight(mode):
    if mode not in WEIGHTS:
        raise ValueError(mode)
    return D / (mode + ".safetensors")


def start(stage, gpu=False):
    begin = c.start()
    if int(c.cost(begin)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Check memory")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    os.umask(0o077)
    if W.stat().st_mode & 0o077:
        raise ValueError("Use private storage")
    return begin


def bind(stage, *more):
    return {
        **PINS,
        **c.common(),
        **c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                R / "source.py",
                R / "fetch.py",
                R / (stage + ".py"),
                f.RECEIPT,
                old.R / "study.py",
                old.R / "source.py",
                old.R / "fetch.py",
                M / "answer_region.py",
                M / "reading_field.py",
                M / "regional_evidence.py",
                M / "reading.py",
                M / "shared_reader.py",
                M / "prompt.py",
                M / "surface.py",
                *more,
            ]
        ),
    }


def release(stage, begin, bound, **kwargs):
    c.verify(bound)
    to = path(stage)
    h = c.save(to, dict(stage=stage, bindings=bound, cost=c.cost(begin), **kwargs))
    to.chmod(0o644)
    print(stage, h, round(c.cost(begin)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Need authentic digest")
    r = c.read(path(stage), pin)
    if r["stage"] != stage or not PINS.items() <= r["bindings"].items():
        raise ValueError("Different study")
    c.verify(r["bindings"])
    return r
