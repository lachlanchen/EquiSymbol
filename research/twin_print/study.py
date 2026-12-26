"""Paired visual rendering and private first-edge training."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "twin-print"
R = Path("research/twin_print")
W = c.HOME / "twin-print"
PARENT = Path(os.getenv("ILM_PROJECT", "../ImagizedLanguageModel"))
PROTOCOL = "add1cd8d5581412c6552b8d1bfa8e07e3e64a6bd19a06ba29f40555b564011d0"
METHOD = "00613a415b6bf222ad1d55687fa3ea87828124f3f0fbcd6a69e8b75a1d7fda72"
REGISTRY = "f3d6221d7ce35b91e0c994c34a50ac0a0637a7f92f8c4e5a8a278166d102ce06"
FITS = ("mean", "affinity")
ARMS = ("plane", *FITS)
SPLITS = ("fitting", "reserved")
BODY = W / "weights"
INPUT = W / "inputs"
QA = "Answer the printed question with the shortest matching span in the passage. Output only the answer, as printed."


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    t = c.start()
    if gpu:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    else:
        assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private directory required")
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "method.md", METHOD)
    return t


def bind(*more):
    return c.common() | c.pins(
        [A / "protocol.md", A / "method.md", R / "__init__.py", R / "study.py", *more]
    )


def read(name, pin):
    if not pin:
        raise ValueError("External digest required")
    x = c.read(path(name), pin)
    assert x["stage"] == name and x["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(x["bindings"])
    return x


def publish(name, t, bound, **values):
    c.verify(bound)
    h = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(t), **values))
    print(name, h, round(c.cost(t)["wall_s"], 3), flush=True)
