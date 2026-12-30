"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "phrase-risk"
R = Path("research/phrase_risk")
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "bb59a0d0cab453568e7503b4dac132c2467fa88b77f07e3b41314a334d953be1"
EARLIER = "80308f9506c7cd5efdb33d47ab43231f2b575187003a29709f36d5032ee00ebd"
ROSTER = "7530e7eaba89a0090ec6544d06b0b543e5f41c818e50f49d95de30fb6106abb4"
COURSE = "ec536d6a1e0e1f75cf5962f110a54f780efc61fa05eba2a9dc04df20a1410126"
SEED = 30270131
ARMS = ("average", "local")
GP = Path("research/screen_energy")
EYE = Path("equisymbol/phrase_risk.py")
CHECK = "73e6a258eac5789f38d7cddd09841c3c800aab3b02f143ee2e1fc96ae94988d3"
SQUAD = c.HOME / "visual-evidence/source/dev-v2.0.json"
DEV = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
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
            c.check(c.BASE / "screen-energy/check.json", CHECK),
            GP / "study.py",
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
