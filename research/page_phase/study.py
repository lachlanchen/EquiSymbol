"""Frozen tests for the spatial origin and whitespace of a page."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "page-phase"
R = Path("research/page_phase")
W = c.HOME / "page-phase"
PARENT = Path(os.getenv("ILM_PROJECT", "../ImagizedLanguageModel"))
PROTOCOL = "5d6b918d72fb365dcc39f0839c29f7157ba6d9520723731deb4877ea6b71684d"
REGISTRY = "f3d6221d7ce35b91e0c994c34a50ac0a0637a7f92f8c4e5a8a278166d102ce06"
VIEWS = ("origin", "patch", "merge", "tight", "lines", "flow")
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
    return t


def bind(*more):
    return c.common() | c.pins(
        [A / "protocol.md", R / "__init__.py", R / "study.py", *more]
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
