"""Immutable inputs and one-shot resource checks for finding evidence in a research article."""

import os
from pathlib import Path

from research.turn_memory import study as previous
from research.turn_memory.study import c, energy

NAME = "scientific-reading"
R = Path("research/scientific_reading")
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "a1885b6d889f18f42103ee53170be7b648a2ece7b0c10425068467b7565f302a"
TREATMENTS = ("match", "joint", "predict", "displaced")
READERS = ("bm25", *TREATMENTS)
MEDIA = ("glyph", "camera")
SEED = 30270105
INDEX = "equisymbol/paper_index.py"
FEATURES = "equisymbol/visual_terms.py"
MODEL = "equisymbol/paper_routes.py"
SOURCE = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"
ARCHIVE = W / "original.tgz"
NATIVE = "equisymbol/article.py"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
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
            c.check(A / "protocol.md", PLAN),
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            previous.R / "study.py",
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
