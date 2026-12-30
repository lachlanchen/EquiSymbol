"""Shared provenance for answering questions over whole journal PDFs."""

import os
from pathlib import Path
from research.ink_span import study as energy
from research.visual_dialogue import common as c
from research.printed_lines import study as paper

__all__ = ["paper", "c", "begin", "finish", "file", "rows", "read"]

NAME = "paper-answers"
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/paper_answers")
PLAN = "57e007d8ab88752f1d901c2b1b0a1cc0bae7ce5108435d992e0dcdcd7da3b405"
PAPER = "4af02f4b13d2b8872293a0a7e523476e1efa47a2c8817a3fddbe36ea2c95214e"
SOURCE = "d518f5664ccab1223585669eb9de2f03a48887514b96474ad5887a5e5d5b8ed0"
PACKAGE = "f7080eb018cb2e3541b9bbaf6cf8484790f1bd71de447f397558a138afe01f07"
ARMS = ("several", "one", "images", "other")
SPLITS = {"new": 149, "earlier": 148}
TOTAL = sum(SPLITS.values())


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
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
            R / "input.py",
            R / "emit.py",
            R / "seal.py",
            R / "grade.py",
            R / "check.py",
            "tests/test_paper_answers.py",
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
