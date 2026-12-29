"""Authenticated assets shared by all three selectors."""

from pathlib import Path

from equisymbol.visual_dialogue import receipt_transfer as api
from research.amount_reader import strips

from . import study as s
from .study import c

SPLIT = "cae09a524293f9ad5e53d51fb447a68194102536397865fbdf5b187c23093535"
CENSUS = "0eb2ee1ef61f4f0809bc8f91da62c91e0ad38383f941e136fa65250e84b06b82"
RULE = "bed75743f107862996271275894a1b8529fe4c7b15b179d7b0ee694772b51242"
DIR = s.W / "state"
TARGET = s.W / "training.jsonl.gz"
DARK = s.W / "training.u8"
ORDER = ["detector", "pen", *api.SYSTEMS]


def path(key):
    if key not in ORDER:
        raise ValueError("No such part")
    return DIR / (key + ".safetensors")


def bindings():
    parents = api.parent()
    assert (
        s.read("reserve", SPLIT)["qualified"]
        and s.read("coverage", CENSUS)["reserve"] == SPLIT
    )
    control = c.read(c.BASE / "detector-transfer/recount.json", s.RECOUNT)["bindings"]
    assert all(
        control[str(addr.relative_to(Path.cwd()))] == api.PAST[k]
        for k, addr in parents.items()
    )
    return [
        *[c.check(f, api.PAST[k]) for k, f in parents.items()],
        c.check(s.A / "learning.md", RULE),
        s.path("reserve"),
        s.path("coverage"),
        *[s.R / (k + ".py") for k in ("targets", "coverage", "contract", "partial")],
        *[s.cord.R / (k + ".py") for k in ("fit", "amounts", "strips", "teach")],
        *[
            s.M / (k + ".py")
            for k in (
                "ink",
                "amount_lens",
                "occupancy",
                "receipts",
                "transfer_amounts",
                "receipt_transfer",
            )
        ],
        Path("research/detector_transfer/train.py"),
        Path("research/detector_transfer/teachers.py"),
        Path("research/stream_runtime.py"),
        Path("research/follow_ink/machine.py"),
        *strips.TYPES,
    ]


def read(stage, digest):
    r = s.read(stage, digest)
    assert r["bindings"][str(s.A / "learning.md")] == RULE and r["split"] == SPLIT
    return r
