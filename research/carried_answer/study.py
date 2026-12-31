"""One question, a learned intermediate strip and a second page. Only aggregate measurements leave the workstation."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "carried-answer"
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/carried_answer")
E = Path("equisymbol")
PARENT = c.HOME / "return-value/cloze.json"
PIN = "6c9b8c73ae7088f931ec5fff1c29795738df4a2359d5085d1970d75e9bf08f37"
PLAN = "98b66174f07ae2a3266b29618aaf540fdf0aa4d663bf281dab7f0afa94c632d1"
MU = "f50731c96553fee5303ce4ad0af1ff5eff56b56ef09843606f1711bdca1b36fb"
PREVIOUS = "7c12a9a5ba4d31756c23d68d5dea14436868771794d0d0593a640be69804705c"
EDITION = "b30a022f901cb83d696db7a5e5b79f50cf544e3617c310557b556cbe4843acf9"
REHEARSAL = "bab95ed3ada3ac4cd24ffb584e1e69cc6996d60a7d4700cc78468c5a5effa382"
COEFFICIENT = 4.0
FITS = ("carry",)
ARMS = ("incoming", *FITS)
SEED = 30270424
EPOCHS = 3
DRAWS = 10000
PAIRS = 96


def key(purpose, record):
    return c.digest(f"{purpose}\t{record}\t{SEED}")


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
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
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
    assert total < 12 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
