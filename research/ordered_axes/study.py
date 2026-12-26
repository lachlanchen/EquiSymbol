"""Selection, layout fit and label-free release."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "ordered-axes"
R = Path("research/ordered_axes")
W = c.HOME / "ordered-axes"
PROTOCOL = "6803d1cd0fd07c48c1568ea9bc2b737d482467e2cd7b57130b7f9b4511130136"
METHOD = "1839397311915f71b129eac3222f5067d3ecf1a6162e3c82e4776d20d1447723"
MODEL = Path("models/glyph-stream/ordered-axes/view.npz")
ORIGINAL = c.HOME / "page-rhythm" / "cmmlu_v1_0_1.zip"
SHA = "22ecf70b28bef447ee7d8aa5fe144f56996762f901a8537b03b7693773c672a6"
CEVAL = "f8d49f925cd8b5b93a0b1d80ec19915b37e544068a02619df33553a24f5ec7ee"
SUBJECTS = "elementary_chinese journalism ethnology high_school_geography philosophy sociology world_religions education".split()
EARLY = "31f2578d9aa2a8048a09b902b882d8911c401c945ace0c2855b79ee13a11960a"
STABLE = "966a09fab7c82d5637b630922320a34cc68630e6b9d5531c2bdd9e13cb3b7d98"
PRIOR = Path("research/page_rhythm")
FACES = ("square", "jpeg", "proportional")
VARIANTS = ("raw", "automatic", "ridge", "forced")
SEED = 1261230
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
