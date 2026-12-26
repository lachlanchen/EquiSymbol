"""Shared observation, output and timing boundaries."""

import os
from pathlib import Path

import cv2
import torch

from equisymbol import visible_prefix as p

from research.reading_edition import study as prev
from research.scan_alphabet import capture
from research.visual_dialogue import common as c

__all__ = ["p", "c", "prev"]
E = c.BASE / "visible-prefix"
R = Path("research/visible_prefix")
W = c.HOME / "visible-prefix"
PIN = "3d6da58412b43db72c9c298e1f8f0ab653c01ac045e3b224e1b27948639b0f83"
Q = dict(
    zh="哪幅图的深色笔画总面积更大？请先答“左”或“右”，再用一句话描述一处可见的差异。若不是两幅不同的图，只答“无”。",
    en="Which drawing has more dark ink in total? Start with Left or Right, then give one visible difference in a sentence. Unless there are two different drawings, answer only Neither.",
)
PLAN = E / "protocol.md"
BEFORE = "c87e447c0fc565710a10f97ed6d418f62a40aef07805be8da1fbaf9335c3540b"
CHECK = "fdeebd3ecd1926d28edfbc4f87ea8606124da93b8d528eeea38418b545b7f2a4"
STAGES = ("write", "sealed", "mask", "review", "result", "recount")


def path(stage):
    if stage not in STAGES:
        raise ValueError("Unknown job")
    return E / (stage + ".json")


def start(stage):
    t = c.start()
    if path(stage).exists():
        raise FileExistsError(path(stage))
    if (stage == "write") != (os.environ.get("CUDA_VISIBLE_DEVICES") == "0"):
        raise RuntimeError("Wrong device")
    c.check(PLAN, PIN)
    assert all(x in PLAN.read_text() for x in Q.values())
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return t


def source():
    raw = c.read(prev.choose.OUT, prev.SOURCE)
    c.verify(raw["bindings"])
    assert len(raw["cases"]) == 64
    return raw


def selection(i):
    pair = [x for x in prev.choose.inputs(i) if x["kind"] == "pair"]
    assert [x["language"] for x in pair] == list(Q)
    return [
        (lang, row["question"], full)
        for lang, row, full in zip(Q, pair, prev.pair(i), strict=True)
    ]


def bind(stage):
    paths = [
        "equisymbol/visible_prefix.py",
        R / "__init__.py",
        R / "study.py",
        PLAN,
        "evidence/stream-v1/pointer/fit.json",
        ".local/stream-v1/book-plates/pointer/ink.safetensors",
        "research/reading_edition/seal.py",
        "research/reading_edition/grade.py",
        "research/reading_edition/recount.py",
    ]
    if stage == "write":
        return (
            prev.bind(*prev.install(True), *paths, R / "write.py")
            | capture.implementation()
        )
    linked = (
        ["research/glyph_citations/mask.py", prev.path("result"), prev.path("recount")]
        if stage == "mask"
        else []
    )
    return c.pins([R / ("seal.py" if stage == "sealed" else stage + ".py"), *linked])


def load(stage, pin):
    if len(pin) != 64:
        raise ValueError("External pin required")
    record = c.read(path(stage), pin)
    assert record["stage"] == stage and record["bindings"][str(PLAN)] == PIN
    c.verify(record["bindings"])
    return record


def publish(t, stage, predecessor=None, **fields):
    files = bind(stage)
    if predecessor:
        key = STAGES[STAGES.index(stage) - 1]
        old = load(key, predecessor)
        files = old["bindings"] | {str(path(key)): predecessor} | files
    c.verify(files)
    now = c.cost(t)
    h = c.save(path(stage), dict(stage=stage, bindings=files, cost=now, **fields))
    print(stage, h, round(now["wall_s"], 3), flush=True)
