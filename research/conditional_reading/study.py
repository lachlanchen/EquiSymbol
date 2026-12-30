"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.reading_windows import study as old

NAME = "conditional-reading"
R = Path("research/conditional_reading")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "faed8681277f459f5a5bef1690d5e555eb840a9e736e7e2818b36fc7bd7e08d7"
ORIGINAL = "bd53bf821684c2ecdf7e5567cfc7b83797806644423a5dc586d5d405e6798baf"
CAMERA = "654819260c4b2e556a1921b4227ee6d599cabad8abe3a8e2d3d5d22d3e48c89c"
PIN = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"
PARTIAL = "bcd0b25cbc3777fde3b3d5cf4d5c8b3a6defb0411235d70d89c1eb8b244246ad"
LESSON = "fa89dfba39e9f7ac8d863f47cb779c823a2c82c8a8512a8e9e67d81e33e60af7"
SHARED = "032e59e83825ad3578542746fa8b4f9252bdbbe0da2110ea93c489d263b515b1"
RELEASE = "1e315649da193569170d8e36c382225e994cd2ab254fbe53b1249ff6f62dac85"
MEMORY = "d7dc9e7d80e17e9483f68ea8a871ed9a64982f081793a760797db3a5db757074"
STUDY = "649816eedd187b029b39dd5314c91935bcb4856e9de7f0bb0f15c35490042a5e"
CONV = "1832e766daca4e0e83ff1ac2b3158e48ea66304546f6ee035e5ea500dfa0d251"
UNKNOWN = 2
SEED = 30270108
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
            c.check(A / "learning.md", LESSON),
            c.check(c.BASE / "shared-turns/check.json", SHARED),
            c.check(c.BASE / "turn-memory/release.json", RELEASE),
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
    return c.digest("conditional-reading/v1\0" + "\0".join(map(str, fields)))
