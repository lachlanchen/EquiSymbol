"""Physical language tests on the ILM development sheets. No answer keys here."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "printed-language"
R = Path("research/printed_language")
W = c.HOME / "printed-language"
PARENT = Path(os.getenv("ILM_PROJECT", "../ImagizedLanguageModel"))
PROTOCOL = "56956dad0c8c1066c2e5614a095517e1d8125c1e9528166dbf3a8d95236741c8"
REGISTRY = "f3d6221d7ce35b91e0c994c34a50ac0a0637a7f92f8c4e5a8a278166d102ce06"
ARMS = ("original", "ink", "plane", "detail")
QA = "Answer the printed question with the shortest matching span in the passage. Output only the answer, as printed."
BOOK = "Continue this passage in its original language and style for one paragraph, then stop. Write only the continuation."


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
