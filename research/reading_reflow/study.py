"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.reading_windows import study as old

NAME = "reading-reflow"
R = Path("research/reading_reflow")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "32dacbd0cab6538513e4f9b0d4386178d5aec6916de0fc2c659847dfc8a55df2"
ORIGINAL = "bd53bf821684c2ecdf7e5567cfc7b83797806644423a5dc586d5d405e6798baf"
RESERVE = "446f4e11b7f25aaa36689d2ac0723b53ff1baed6e5b6c26c8bc815c6c98de94c"
COURSE = "96e00b64502a1923fbd2bcb3e7dc721a96a208fdef8866b152a8ec1abfb383cb"
CAL = "188fa87bef1fb21c213ed48b901df873d618a7f2f125bf492a9e4b42776d5fd3"
PIN = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"
EARLY = "a8bf8ba871d45a925a49963dd53f27941c2777b225cf33e4dcc0851710a37587"
LANG = old.LANG
ARMS = ("original", "flow", "point", "region", "separate")
VIEWS = ("clean", "jpeg", "serif")
PANELS = ("previous", "further")
SEED = 30270101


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
    return c.digest("reading-reflow/v1\0" + "\0".join(map(str, fields)))
