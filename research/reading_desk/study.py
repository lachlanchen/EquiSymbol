"""Fixed scope of the combined reading desk comparison."""

from __future__ import annotations

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.open_sheet import study as old
from research.open_sheet.emit import pins as base

P = "156f6f5d7fcc59cc33013c5b542a95bdbf352ebe418a05d6c26bfbcc47b85ecb"
L = "3d15322b8e6855511d671e2b928d83bbd44cfc7c0cdf5f344605923feb26e9ab"
M = "08584f2c736f7d6a1a30d1d8056ef45ad4490dad407944781cc3e7ba50359cd5"
A = c.BASE / "reading-desk"
W = c.HOME / "reading-desk"
R = Path("research/reading_desk")
OUTPUT = W / "transcripts"
DATA = "turns.jsonl.gz"
INK = "stream.zip"
N = 32
QUESTION = "Which part of the page supports that answer? Give one short phrase."
BUDGET = 22 << 30


def address(name):
    return A / (name + ".json")


def select(rows):
    return [p for p in old.grouping(rows) if len(p) > 1][:N]


def begin(name, gpu=False):
    t = c.start()
    if not gpu and (
        int(c.cost(t)["memory.max"]) > 8 << 30
        or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ):
        raise RuntimeError("Expected a CPU verification")
    if address(name).exists():
        raise FileExistsError(address(name))
    b = {
        str(A / f): k
        for f, k in (("protocol.md", P), ("state.md", M), ("proof.json", L))
    }
    c.verify(b)
    return t, b | c.pins(
        [
            R / "study.py",
            "research/formal/ReadingDesk.lean",
            c.M / "reading_notebook.py",
            "research/open_sheet/study.py",
            "research/open_sheet/emit.py",
        ]
    )


def signed(name, pin):
    if not pin or len(pin) != 64:
        raise ValueError("Supply the external digest")
    entry = c.read(address(name), pin)
    binding = entry["bindings"]
    if (
        entry["stage"] != name
        or binding[str(A / "protocol.md")] != P
        or binding[str(A / "proof.json")] != L
    ):
        raise ValueError("Incorrect evidence")
    c.verify(binding)
    return entry, binding | {str(address(name)): pin}


def publish(stage, t, b, **fields):
    c.verify(b)
    pin = c.save(
        address(stage), dict(stage=stage, cost=c.cost(t), bindings=b, **fields)
    )
    print(stage, pin, round(c.cost(t)["wall_s"], 2), flush=True)


def model_pins():
    return base() | c.pins(
        ["equisymbol/sightline_model.py", c.M / "reading_notebook.py"]
    )
