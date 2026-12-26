"""Shared addresses. Keep private book outputs off the public tree."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.inline_glyphs import choose, prepare
from equisymbol.visual_dialogue import page_alphabet as pa

A = c.BASE / "page-alphabet"
W = c.HOME / "page-alphabet"
R = Path("research/page_alphabet")
CACHE = W / "activations"
M = c.M / "page_alphabet.py"
PLAN = "fc2e3ea9a01fc6aa6cbfc9aa7b8bfc0bdc5a0433d477ab224527a6c2bb8f061c"
PLANES = "c1b5ac328beefa576c93308946e4d35c18a92e92711e43ee4cbc19a56ddf58ef"
REQUESTS = "c0f8baed0bce796e303ba294164cce32bacd0b84381031058ab9fa42bc2ed7bd"
OLD = "91232c90a4540b2c907f2449b66c453dc8df18478fa7e8d3f568aac3ab248fc7"


def path(name):
    return A / (name + ".json")


def weights(mode):
    if mode not in pa.MODES:
        raise ValueError(mode)
    return W / (mode + ".safetensors")


def begin(name, gpu=False):
    start = c.start()
    if gpu != (os.environ.get("CUDA_VISIBLE_DEVICES") == "0"):
        raise ValueError("Wrong assigned device")
    if not gpu and int(c.cost(start)["memory.max"]) > 14 << 30:
        raise ValueError("CPU phase too large")
    c.check(A / "protocol.md", PLAN)
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    return start


def bind(*extra):
    return c.common() | c.pins(
        [
            M,
            A / "protocol.md",
            R / "__init__.py",
            R / "study.py",
            c.M / "inline.py",
            c.M / "network.py",
            c.M / "prompt.py",
            c.M / "volume.py",
            c.M / "library.py",
            c.M / "surface.py",
            c.R / "learn.py",
            c.R / "blocks.py",
            c.R / "fit.py",
            c.R / "prepare.py",
            "research/reading_field/study.py",
            "research/ink_prediction/learner.py",
            "research/reading_rotation/precision.py",
            choose.R / "choose.py",
            choose.R / "prepare.py",
            choose.R / "learn.py",
            choose.R / "traces.py",
            choose.SOURCE,
            prepare.LABEL,
            *extra,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("Use a previous external digest")
    x = c.read(path(name), pin)
    if x["stage"] != name or x["bindings"].get(str(A / "protocol.md")) != PLAN:
        raise ValueError("Different stage")
    c.verify(x["bindings"])
    return x


def publish(name, start, bound, **kw):
    c.verify(bound)
    sig = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(start), **kw))
    print(name, sig, round(c.cost(start)["wall_s"], 3), flush=True)
