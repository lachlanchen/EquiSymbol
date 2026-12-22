"""Scope, authenticated dependencies and one-use receipts for the visual reader."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.glyph_reentry import study as optics
from research.printed_address import source as pages

A = Path("evidence/stream-v1/word-binding")
R = Path("research/word_binding")
W = Path.home() / ".cache/equisymbol/word-binding"
D = Path("models/glyph-stream/word-binding")
M = c.M
SEED = 1200448
STAGES = ("source", "observe", "fit", "emit", "seal", "result", "recount", "product")
CONDITIONS = ("binding", "mean", "selection", "shuffle", "blind")
MODES = (*CONDITIONS, "peak", "large", "metric")
VIEWS = ("intact", "exchanged", "erased")
SOURCE = "c827ef4bff40ecf8c3f5978767c6d945cfd23c452938282d07cec5f1bb1dd5d6"
RECOUNT = "ffa8865f57630b53f648ed6e768f834ceafae21c5df463a84fa7d4abcc09d700"
PINS = {
    str(
        A / "protocol.md"
    ): "9c903600ea6313eff46e5149476f25b43c41f781ed7f4e84cd20cafd968bdb3d",
    str(
        A / "proof.json"
    ): "2579ad136745929635f6877208528379bdb6db4b3eab1a7305556fdc73d1c338",
    str(
        A / "method.md"
    ): "9566e3c58e976468f5c6d0ba3e0d680f6abdf73b4d68d70d3071f6696a550e50",
    str(optics.path("source")): SOURCE,
    str(optics.prior.path("recount")): RECOUNT,
}


def path(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    return A / (stage + ".json")


def weight(mode):
    if mode not in CONDITIONS:
        raise ValueError(mode)
    return D / (mode + ".safetensors")


def begin(stage, gpu=False):
    t = c.start()
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 16) << 30:
        raise ValueError("Memory limit")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise PermissionError("Private storage required")
    return t


def bind(*more):
    return (
        optics.bind(
            M / "binding_eyes.py",
            M / "word_binding.py",
            M / "search_ink.py",
            M / "word_vision.py",
            "research/formal/WordBinding.lean",
            R / "__init__.py",
            R / "study.py",
            optics.R / "train.py",
            optics.R / "dataset.py",
            "research/reading_field/study.py",
            "research/stream_runtime.py",
            "research/follow_ink/machine.py",
            *more,
        )
        | PINS
    )


def publish(stage, t, b, **record):
    c.verify(b)
    if not PINS.items() <= b.items():
        raise ValueError("Missing bindings")
    p = path(stage)
    k = c.save(p, dict(stage=stage, cost=c.cost(t), bindings=b, **record))
    p.chmod(0o644)
    print(stage, k, round(c.cost(t)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Missing external SHA")
    p = path(stage)
    r = c.read(p, pin)
    if r["stage"] != stage or not PINS.items() <= r["bindings"].items():
        raise ValueError("Invalid release")
    c.verify(r["bindings"])
    return r, r["bindings"] | {str(p): pin}


def inputs():
    return pages.data("validation", pages.roster(optics.SOURCE))
