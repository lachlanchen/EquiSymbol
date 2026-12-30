"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.reading_windows import study as old

NAME = "shared-turns"
R = Path("research/shared_turns")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "e3dee23580e2778c7732737d9fcda3a637ca6fbf86fb68a6dd8110abf6adf1e1"
ORIGINAL = "bd53bf821684c2ecdf7e5567cfc7b83797806644423a5dc586d5d405e6798baf"
CAMERA = "654819260c4b2e556a1921b4227ee6d599cabad8abe3a8e2d3d5d22d3e48c89c"
PIN = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"
PARTIAL = "bcd0b25cbc3777fde3b3d5cf4d5c8b3a6defb0411235d70d89c1eb8b244246ad"
ARMS = ("tagged", "shared")
UNKNOWN = 2
SEED = 30270103
CENSUS = "106b5ddd910fbb311059dd3cfc2e2e52aea7844beae85bfdf7e3663bb2a305c1"
REPRINT = "e5f675f32b29bd0f890992c9fb3433c1c4b388ddc913c74556a42686680af72b"
COURSE = "96e00b64502a1923fbd2bcb3e7dc721a96a208fdef8866b152a8ec1abfb383cb"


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
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(old.path("check"), ORIGINAL),
            c.check(c.BASE / "reading-reflow/check.json", CAMERA),
            old.R / "study.py",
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
    return c.digest("shared-turns/v1\0" + "\0".join(map(str, fields)))
