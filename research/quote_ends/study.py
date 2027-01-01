"""Supervise the extent of selected glyphs without changing the reader."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "quote-ends"
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/quote_ends")
E = Path("equisymbol")
PARENT = c.HOME / "carried-answer/carry.json"
PIN = "b3abdeda34dc9c8fd9cb15b5cd3d7edd4cf0719e3286fb2ff1a738fce8182297"
PRIOR_INPUTS = "ac69053af91a2b98397f5772c98eb920b818fafeff40a05dcd8e2a1fe3137789"
PRIOR_TRAIN = "09aef754c71a02482655d63a23f02e3c563509840ea7805fafd5b5235f2e8a0f"
PRIOR_READ = "eed785387134b4765a92e67d06cd323abc21a080e1b40cf745fe2013d88d7e6c"
PRIOR_CHECK = "9d32504a961544f6d914b563c1af960738d6a93b7d4e0f572d4d882a4701e5fd"
PLAN = "f3c06aaf09a6cc858760e1ce5c6fb3f631c6baedda1cd3bd6b33af4d3c6f0272"
MU = "f50731c96553fee5303ce4ad0af1ff5eff56b56ef09843606f1711bdca1b36fb"
PREVIOUS = "7c12a9a5ba4d31756c23d68d5dea14436868771794d0d0593a640be69804705c"
EDITION = "b30a022f901cb83d696db7a5e5b79f50cf544e3617c310557b556cbe4843acf9"
REHEARSAL = "bab95ed3ada3ac4cd24ffb584e1e69cc6996d60a7d4700cc78468c5a5effa382"
COEFFICIENT = 4.0
FITS = ("ends",)
ARMS = ("ordinary", *FITS)
SEED = 30270424
EPOCHS = 2
DRAWS = 10000
PAIRS = 128
BOOT = 30270426


def key(purpose, record):
    return c.digest(f"quote-ends/{purpose}\t{record}\t{SEED}")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *extra, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (18 if gpu else 11) << 30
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
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            c.check(c.BASE / "answer-bridge/edition.json", EDITION),
            c.check(PARENT, PIN),
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/crossed_lessons/study.py",
            *extra,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        measure = energy.measure(board)
        assert measure["allocated"] < 23 << 30
        values["board"] = measure
    c.verify(b)
    cost = c.cost(t)
    assert cost["wall_s"] < 10800
    assert cost["memory.swap.peak"] == "0"
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 4 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


PREVIOUS_DATA = "2182a66d76957dc6b7f9cc1779eb1e7069f0f2744f5e62344582a044b650f3e4"
COURSE = "997663a6af551eb7ab34a31d171e96c56e83fc8c8d6f7fbfd9b78339ba8f6785"
ORDINARY = "cc603b2b8f6119d49104df9dfa08afa420f78f94e6c9dc182a3044379862bdf9"
CHECK = "72cca4333bee4902f15cdc589fce8a821763a82b6b31c69b1267a443e232a44d"
