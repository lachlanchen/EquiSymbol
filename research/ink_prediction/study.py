"""One fixed comparison. Inputs, weights and outputs have separate receipts."""

import os
from pathlib import Path

from research.visual_dialogue import common as c

A = c.BASE / "ink-prediction"
R = Path("research/ink_prediction")
M = c.M
W = c.HOME / "ink-prediction"
WEIGHTS = Path("models/glyph-stream/ink-prediction")
PLAN = "eeac971dbf3bd3869129dcde761c4e1b237047fa312e2970b05329408fc2632a"
FIT = "af3ff5debc2836f4fece7da01d0c74cd72f516018bc1b19eb1ca90620a1576ae"
REPLAY = "8fe01c3084122a3ef2a30b329c278973561f09f0f5720af4091ed4ba3a4b4388"
CASES = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
TRAIN = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
FOLDER = "8b"
SEED = 1200413
TRAINED = ("answer", "shuffle", "ink")
ARMS = ("original", *TRAINED)
N = 5000
PREVIOUS = 3271
MODES = ("photograph", "typed")


def path(stage):
    return A / f"{stage}.json"


def begin(stage, *, cuda):
    start = c.start()
    if int(c.cost(start)["memory.max"]) > (20 if cuda else 8) << 30:
        raise RuntimeError("Unexpected memory allowance")
    if not cuda and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Expected a CPU phase")
    if path(stage).exists():
        raise FileExistsError(path(stage))
    c.check(A / "protocol.md", PLAN)
    return start


def publish(stage, start, bindings, **data):
    c.verify(bindings)
    sha = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(start), **data)
    )
    print(stage, sha, round(c.cost(start)["wall_s"], 3), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("External seal required")
    obj = c.read(path(stage), pin)
    if obj["stage"] != stage or obj["bindings"].get(str(A / "protocol.md")) != PLAN:
        raise ValueError("Different comparison")
    c.verify(obj["bindings"])
    return obj


def bind(*files):
    c.check(A / "protocol.md", PLAN)
    return {
        **c.common(),
        **c.pins([A / "protocol.md", R / "study.py", R / "__init__.py", *files]),
    }
