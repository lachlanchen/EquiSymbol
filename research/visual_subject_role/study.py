"""Shared release, model and data bindings for the visual subject tests."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.visible_subject import study as old
from .collect import BASE as W, S as A, SEED

R = Path("research/visual_subject_role")
M = c.M
D = Path("models/glyph-stream/visual-subject-role")
PINS = {
    str(
        A / "protocol.md"
    ): "f9eda5d1428b1deefe436ea61b440d48aa40c86b71b2bcf4e5be94cb7dfd8460",
    str(
        A / "method.md"
    ): "2283c954aabc75a2fc14bb2513f79637df22bc366718cc31e58678a64150ab70",
    str(
        A / "proof.json"
    ): "1e26f9f0111cefc680ef73b8841fe3f146597ebc2f56dae9300348c87a44a3c9",
    str(
        A / "qualification.json"
    ): "f1a24a6e4ffec92c5c6041796735d1662dab6d6c4e85da6b9b79dfe555352389",
    str(
        A / "screen.json"
    ): "3448cb8a8e879a7bc873acdd439ae763a61cca42163421f15c903b1d5dd9cf7d",
    str(
        A / "sources.md"
    ): "a27539905194bea3688153085eb9584ba4c77343704f8230ef841e30dd94a287",
    str(
        old.path("sources")
    ): "7e4335f496b424dd3e8e339ba72819b77abb99f0127380317d7382f75930610c",
    str(
        old.path("fit")
    ): "b9d4542bab5e879cc9c2e8dbce764c146e732c4ab34144ac2a0ab9cbfb37da06",
    str(
        old.path("alphabet")
    ): "00982bc0e066cd1be3ab2d197a8ece161a9b6c45d130f354df39034cf7022fcf",
}
READERS = ("group", "global", "local", "point", "previous")
FITS = ("local", "global", "group")
SETS = 12288
N = 4 * SETS
RUNS = (
    "source",
    "train",
    "trial",
    *FITS,
    "emit",
    "seal",
    "result",
    "recount",
    "product",
)


def path(stage):
    if stage not in RUNS:
        raise ValueError(stage)
    return A / (stage + ".json")


def weight(name):
    if name not in FITS:
        raise ValueError(name)
    return D / (name + ".safetensors")


def key(name):
    return c.digest(f"role/{SEED}/{name}")


def begin(stage, gpu=False):
    t = c.start()
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Memory")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    os.umask(0o077)
    if W.stat().st_mode & 0o077:
        raise ValueError("Use private home storage")
    return t


def bind(*extra):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "collect.py",
                R / "study.py",
                old.R / "study.py",
                M / "spot_ink.py",
                M / "fovea.py",
                M / "shape_names.py",
                M / "subject.py",
                M / "subject_patches.py",
                *extra,
            ]
        )
    )


def publish(stage, t, bound, **data):
    c.verify(bound)
    f = path(stage)
    h = c.save(f, dict(stage=stage, bindings=bound, cost=c.cost(t), **data))
    f.chmod(0o644)
    print(stage, h, round(c.cost(t)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Need a digest")
    f = path(stage)
    r = c.read(f, pin)
    if r["stage"] != stage or not PINS.items() <= r["bindings"].items():
        raise ValueError("Changed registration")
    c.verify(r["bindings"])
    return r, r["bindings"] | {str(f): pin}
