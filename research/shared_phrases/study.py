"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

from research.conditional_reading import study as old

NAME = "shared-phrases"
R = Path("research/shared_phrases")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "5c02068d0966ba98f191a09ac4ed5f68c454530af75e7d92fde7c3255a1287ab"
PRIOR = "6ee76eeebfd75603df5beab5d5ef37157c59321d02469d84c47685eeaf6ca180"
PROJECT = "5e25551d72fa9569f327611a5015ba37151ada7785bfd7500484f68af8b81375"
TRAIN = "d842e4995a3a661b7ca074d7c480e6505be5e04d58ff109e338fb8fb578a9900"
RUN = "6daa6daa67c85d2cddc316d5328fcd1d2c58eb8434bb2aff9999eb503828e6fb"
SEAL = "13a6a2aea354cb6b0968619189b8df65446f46f3beb38b2d7eaf600ce0c4076d"
CHECK = "a36a54638c18335d2939f07abf83bc14082458f8ab7617972f2dafeb4388cacb"
SEED = old.SEED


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
            c.check(old.path("fit"), TRAIN),
            c.check(old.path("check"), CHECK),
            E / "shared_phrases.py",
            E / "context_weights.py",
            "research/question_policy/study.py",
            "research/question_policy/routes.py",
            "research/question_policy/verify.py",
            old.R / "seal.py",
            old.R / "emit.py",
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
