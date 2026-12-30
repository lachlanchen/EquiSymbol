"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "answer-briefly"
R = Path("research/answer_briefly")
A = c.BASE / NAME
W = c.HOME / NAME
S = Path("equisymbol/document_eye")
PLAN = "02f41663a53d5c9989ea4ac82fdad657b7bfe93d400293074af4433c4d3f955a"
OLD = "f5af8814101ead74b267f30b9f511f67606a2e7de6e16acfe0284748dc7c12a6"
EARLIER = "6da81934c5c7b396f6e366f17cfe92cc0d5099e2824a3b69d02ae251108b1215"
ARCHIVE = "f77ac6bf6306e98816c5c047880db71a3c67d2f1491b169896d63e9bb14ef3d3"
LANGS = ("en", "zh_cn", "zh_tw")
ARMS = ("vision", "photograph", "short", "print", "symbols", "combined")
CLASSES = ("entity", "date", "number", "number_with_unit")
SEED = 30270122
SIZE = 96
FILE = c.HOME / "open-questions" / "mkqa.jsonl.gz"
LIMIT = 192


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
            c.check(c.BASE / "open-questions/check.json", OLD),
            c.check(c.BASE / "open-questions/questions.json", EARLIER),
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
