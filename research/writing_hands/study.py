"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "writing-hands"
R = Path("research/writing_hands")
A = c.BASE / NAME
W = c.HOME / NAME
S = Path("equisymbol/document_eye")
PLAN = "7ee69039e1b367513d772556ee512151030c3ef18c727997c34eed4b8fc7c62a"
LEGACY = "4af02f4b13d2b8872293a0a7e523476e1efa47a2c8817a3fddbe36ea2c95214e"

SEED = 30270125
STOCK = "e6fd16291d344946e09f63078234f9682caa5085b5b4de1f6a202ce6d45dbadb"
MATERIAL = "93a3b88d9974e1d3d0735f63a859e42da3267630ae9aaa910ad4884f10c28118"
CHECK = "1e82e00a31927302489daf008d53bd89b62f11b7bbf5d09ac24b716b41cb72ee"
RESTORE = "87ef670375f82f90d4614a44e37aa671ef4261ed1294dd86fc6fed29aa34e3db"
ROSTER = "a1668942c08828ea539ce3abc4f95eb901b1bf9762268c38c29164d81b33c211"
WRITING = "36a48eacc25d9b2bba42df864021d141d89a5779d78d47d4c5db513ea00f0036"
ARMS = ("print", "hands", "predict")
ALL = ("original", *ARMS)
EPOCHS = 16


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
