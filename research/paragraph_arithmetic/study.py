"""Bind the physical reader, published task metric and complete course."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "paragraph-arithmetic"
R = Path("research/paragraph_arithmetic")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "77834513d1eacecc10a2103f27e2bec1b90914b2070e628172878cbcd46ca4cb"
INDEX = c.BASE / "direct-reader/cited.json"
ROOT = "b78264c07b8d3c9ff3835eae39f337c08c4bae83e849ed590af4bfd08df7749e"
SOURCE = "39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
METRIC = "589abfbb8a85760cdb3d30381068acb4545c82076311c2da5a112e283193e0a2"
SEED = 30270170
ARMS = ("places", "order")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (21 if gpu else 11) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    if gpu:
        import torch

        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(INDEX, ROOT),
            c.check(W / "drop.zip", SOURCE),
            c.check(W / "evaluator.orig", METRIC),
            A / "kernel.json",
            A / "law.md",
            E / "numerical_vision.py",
            E / "number_places.py",
            E / "phrase_reader.py",
            E / "evidence_reader.py",
            E / "window_reader.py",
            E / "phrase_runs.py",
            E / "phrase_runs.cpp",
            E / "visual_cache.py",
            "radial/stream_image_pointer.py",
            "radial/stream_selection_input.py",
            "research/formal/PaperArithmetic.lean",
            "tests/test_numerical_vision.py",
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        v = energy.measure(board)
        assert v["allocated"] < 23 << 30
        values["board"] = v
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **values))
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def key(*fields):
    return c.digest("paragraph-arithmetic/v1\0" + "\0".join(map(str, fields)))
