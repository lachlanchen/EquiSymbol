"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "wide-reading"
R = Path("research/wide_reading")
A = c.BASE / NAME
W = c.HOME / NAME
S = Path("equisymbol/document_eye")
PLAN = "4fce8c4ed6874e5085db3296abbcfa45e6fbfe55fcd8e37e1cfa5aac6cb1be90"
BASE = Path("research/reading_volume")
PRIOR = "91d18c015aca3f08ed24ae9a95e619c8d563916a02fe8c8177ddf97e63ebd7fd"
LEGACY = "4af02f4b13d2b8872293a0a7e523476e1efa47a2c8817a3fddbe36ea2c95214e"

SEED = 30270127
LANG = ("en", "zh")
ARMS = ("pair",)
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

        assert not torch.cuda.is_initialized()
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
            c.check(c.BASE / "printed-lines/check.json", LEGACY),
            c.check(c.BASE / "reading-volume/check.json", PRIOR),
            *[
                BASE / (k + ".py")
                for k in "study reserve print_pages emit measure seal grade verify".split()
            ],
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
