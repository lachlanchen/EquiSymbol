"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "article-answers"
R = Path("research/article_answers")
A = c.BASE / NAME
W = c.HOME / NAME
S = Path("equisymbol/document_eye")
PLAN = "e0f04620e44bb705861be3b3e07dc97d4890059531d395a337d90211bcd833fc"
ARCHIVE = "7f3a4d2a008a4f69ae4872a3453fabe5ecd99d335b00081070ed60a16f7688e9"
CHECK = "b9eb255c9e727d2d3323cd85901ba9b2e8280f474723cf2d34042c45c5ad446e"
ORDER = "ea5ebab7fd63975f4de9489176f1f934a407f533270e8d0b456344e4d783fa1e"
SEED = 30270110
ARMS = ("picture", "gallery", "single", "several", "bm25", "other")
CHUNKS = 3
SIZE = 281
QUESTIONS = 1005
READY = "plan.jsonl.gz"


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
        # The application holds the shared device reservation before the first allocation.
        import torch

        assert not torch.cuda.is_initialized()
        torch.set_num_threads(1)
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(A / "protocol.md", PLAN),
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
