"""Admission, model bindings and private paths for the idiom study."""

from __future__ import annotations
from pathlib import Path
import os

from research.surprising_ink import study as prior
from research.surprising_ink import prepare, train
from .source import c, HERE, PUBLIC, HOME, PLAN, EDITION, GROUPS

PROOF = "5507f7e3940cf625b4f9f324f8eb27d1ae75ffb8bc818d14b259677316617fa3"
READER = "6f55e45c340a7a69a28b4fe708db8f8fadf8fd74cc0e8cb5a11eed957f201337"
SHUFFLED = "8d6f5fe295f00147bdab8a85c806a79a7518900ba1087ead44fd821fc894f1d9"
V = 8192
PINS = {
    str(PUBLIC / "edition.json"): EDITION,
    str(PUBLIC / "protocol.md"): PLAN,
    str(PUBLIC / "proof.json"): PROOF,
}
PHASES = ("material", "measure", "emit", "seal", "assess", "recount", "service")
SPLITS = GROUPS
M = Path("equisymbol/visual_dialogue")
A = PUBLIC
W = HOME
R = HERE
WEIGHTS = prior.WEIGHTS


def training():
    p, b = prior.load("meaning", READER)
    q, f = prior.load("permutation", SHUFFLED)
    data, extra = prior.load("train-data", p["data"])
    if (
        p["checks"] != q["checks"]
        or q["control_for"] != READER
        or p["data"] != q["data"]
    ):
        raise ValueError("Unmatched training")
    for tag, run in (("meaning", p), ("permutation", q)):
        c.check(WEIGHTS / (tag + ".safetensors"), run["weights"])
    c.check(WEIGHTS / "atlas.npz", data["files"]["atlas.npz"])
    return data, b | f | extra


def path(k):
    if k not in PHASES:
        raise ValueError(k)
    return A / (k + ".json")


def begin(k, gpu=False):
    t = c.start()
    if not __debug__ or bool(os.environ.get("CUDA_VISIBLE_DEVICES")) != gpu:
        raise RuntimeError("Require checks and assigned device")
    if not gpu and int(c.cost(t)["memory.max"]) > 8 << 30:
        raise RuntimeError("CPU budget")
    if path(k).exists():
        raise FileExistsError(k)
    os.umask(0o077)
    if W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.verify(PINS)
    return t


def bind(*extra):
    return PINS | c.pins(
        [
            R / "__init__.py",
            R / "source.py",
            R / "study.py",
            M / "idiom_paths.py",
            M / "ink.py",
            M / "gap_decision.py",
            M / "gap_reader.py",
            "radial/stream_folio.py",
            "research/formal/IdiomPaths.lean",
            "research/visual_dialogue/common.py",
            prior.P / "study.py",
            prior.P / "train.py",
            prior.P / "prepare.py",
            WEIGHTS / "atlas.npz",
            WEIGHTS / "meaning.safetensors",
            WEIGHTS / "permutation.safetensors",
            *extra,
        ]
    )


def save(k, t, b, **data):
    cost = c.cost(t)
    if (
        not PINS.items() <= b.items()
        or int(cost["memory.swap.peak"])
        or cost["wall_s"] >= 7200
    ):
        raise RuntimeError("Invalid run")
    c.verify(b)
    key = c.save(path(k), dict(stage=k, cost=cost, bindings=b, **data))
    path(k).chmod(0o644)
    print(k, key, round(cost["wall_s"], 2), flush=True)


def read(k, pin):
    if not pin:
        raise ValueError("Missing receipt")
    data = c.read(path(k), pin)
    if data["stage"] != k or not PINS.items() <= data["bindings"].items():
        raise ValueError("Invalid receipt")
    c.verify(data["bindings"])
    return data, data["bindings"] | {str(path(k)): pin}


def bank(tag):
    return prepare.BANK / (tag + ".u16")


def permutation(tag):
    return train.permutation(tag)
