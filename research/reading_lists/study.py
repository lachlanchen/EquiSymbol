"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.answer_sets import study as old

NAME = "reading-lists"
R = Path("research/reading_lists")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "4106cde895544f659daeeef696e6a0ae9f8f8861789b2e481ef8885d75e1ad58"
METHOD = "a9126851e4dfc26e51d45c10c427f2910b7d619589ed497321c176d583ad2a51"
ORIGINAL = "be840457134ed258b407b13d568b0c29e074d30678f74783415bdf50a54d4487"
STOCK = "00fcc9d25b1c171e16fd7e5bd7c1998d35a4b355718f27eb14856f694db52653"
READ = "0b19dab62abec2f437612775bfb84f0a8a12a9bfc4aa438eac582fc257401418"
SEED = 30270112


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
            c.check(A / "method.md", METHOD),
            c.check(old.path("seal"), STOCK),
            c.check(old.path("read-pooled"), READ),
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
