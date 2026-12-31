"""Rehearse the old distribution, then restore a single model on new linked pages."""

from pathlib import Path
import os
from research.answer_bridge import study as first
from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "retained-actions"
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/retained_actions")
PLAN = "f1b6aec4e7707600601e75e31656e4c4a0acee98244010d4fe4235236618b6ff"
EARLIER = "a44168b3eab564856968554bc182def9a4ef9ec3e19da2ea595a7e88dd2d6d43"
PANEL = "f50731c96553fee5303ce4ad0af1ff5eff56b56ef09843606f1711bdca1b36fb"
COURSE = "303091737f0fe2a3413cb867080afbc8efe4cff4ad4bf3ba1aaed7a167873717"
CONTROL = "360989621acfb0f6ca10d1d594104b8eb2b1786420760da6fda6322e8e4c9bc5"
FITS = ("preserve", "third_preserve", "third_separate")
ARMS = ("incoming", "separate", *FITS)
SEED = 30270422
DRAWS = 10000
COEFFICIENT = 4.0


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
            c.check(first.path("edition"), first.EDITION),
            c.check(first.path("check"), EARLIER),
            c.check(first.path("population"), PANEL),
            c.check(first.path("course"), COURSE),
            c.check(first.path("read"), CONTROL),
            first.R / "study.py",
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
    assert total < 8 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
