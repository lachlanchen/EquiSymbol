"""One frozen enrolment and one group of specialist teachers."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c
from research.shared_turns import study as previous

NAME = "reading-together"
R = Path("research/reading_together")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "6a20c88db2187e478126574384e0305b1d89b20dd899285ba15e6bdb571954e9"
CENSUS = "2c7050b2c0f7ae9add9d12dd6d9e13479ff62ad42a0741c5c2919271cb2a988d"
COURSE = "dbeb81d4402f84e2a681b0e15a80267e97fff2ed68007ee2762e2e386fc8c3e5"
HISTORY = "649816eedd187b029b39dd5314c91935bcb4856e9de7f0bb0f15c35490042a5e"
VERIFY = "032e59e83825ad3578542746fa8b4f9252bdbbe0da2110ea93c489d263b515b1"
DIALOGUE = "c5a96c41482f5c25a4bbbe2b5cdad13c4937b3bcba7ff679e82f51837057b915"
SEED = 30270143
ARMS = ("warm", "branches", "full")
UNKNOWN = 2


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
            c.check(previous.path("course"), COURSE),
            c.check(previous.path("roster"), CENSUS),
            c.check(previous.path("check"), VERIFY),
            previous.R / "study.py",
            R / "learning.py",
            R / "train.py",
            A / "kernel.json",
            A / "law.md",
            E / "reading_together.py",
            "research/formal/ReadingTogether.lean",
            "tests/test_reading_together.py",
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
    return c.digest("reading-together/v1\0" + "\0".join(map(str, fields)))
