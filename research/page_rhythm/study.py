"""Selection, layout fit and label-free release."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "page-rhythm"
R = Path("research/page_rhythm")
W = c.HOME / "page-rhythm"
PROTOCOL = "0b4172285cf9a75ec89d7dd15f2df5d5384b593ade794be347bdab0913d9aac1"
METHOD = "b7475471c79cbc6c9177c7f8660d2ed1229bb024a71f8a81c7cda033ed49b565"
MODEL = Path("models/glyph-stream/page-rhythm/layout.json")
ORIGINAL = W / "cmmlu_v1_0_1.zip"
SHA = "22ecf70b28bef447ee7d8aa5fe144f56996762f901a8537b03b7693773c672a6"
CEVAL = "f8d49f925cd8b5b93a0b1d80ec19915b37e544068a02619df33553a24f5ec7ee"
SUBJECTS = "ancient_chinese modern_chinese chinese_literature chinese_history chinese_food_culture arts world_history logical".split()
FACES = ("square", "jpeg", "proportional")
VARIANTS = ("raw", "automatic", "forced")
SEED = 1200797
PLANS = W / "plans.jsonl.gz"
KEYS = W / "keys.jsonl.gz"
STORE = W / "inputs"
OUTPUT = W / "packets"
CAP = 16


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
