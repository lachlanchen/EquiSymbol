"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.reading_windows import study as old

NAME = "two-questions"
R = Path("research/two_questions")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "c7c2489b063ef352cd3fc3cce13307849f180a3dd4fe56f0c896d2f800605a04"
ORIGINAL = "bd53bf821684c2ecdf7e5567cfc7b83797806644423a5dc586d5d405e6798baf"
CAMERA = "654819260c4b2e556a1921b4227ee6d599cabad8abe3a8e2d3d5d22d3e48c89c"
PAGES = "9fae7cce35f6ef307f25ba62629cadff23d8bff06562ccf2c01c81c7fe17966e"
EARLIER = "810666a2f3294a2373fcc5d2d1b6b672a19a241329d600be03c12079c30b96c9"
SEED = 30270106
CENSUS = "106b5ddd910fbb311059dd3cfc2e2e52aea7844beae85bfdf7e3663bb2a305c1"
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
            c.check(c.BASE / "reading-confirmation/requests.json", PAGES),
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
    return c.digest("two-questions/v1\0" + "\0".join(map(str, fields)))
