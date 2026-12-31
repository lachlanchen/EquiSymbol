"""Signed materials and execution limits for reading with two shifted streams."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.ink_span import study as energy

NAME = "two-sided-ink"
R = Path("research/two_sided_ink")
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "069d759ff5337898664ceb87f68f12affca89418936d7ef9249be9a822eb29aa"
GRAPH = "9c454eb72f05e861477c368416e8ca70f028cf54b561b6a59b339dd6282d9a2c"
CHECK = "b39c09be5d7887aa61445df957e8329ec8419638c515b3af49e0ca1257f0c7f1"
STORY = "aa936d1edbea2d39572bdaf42edf2c16f264d7685cebaf22aec6d5ce809a62ed"
STORY_CHECK = "35dad5bedc71aa6d8d3085a09a7866117378375e7963b8f4ce8eb4268a1b07fb"
CORPUS = "ad128fb3bdb758444c4529ddf122a563dede2ddf831df63c936544410f499390"
SEED = 30270411
BATCH = 256
NEW = ("dense", "product")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.is_dir()
        and W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    if gpu:
        import torch

        assert not torch.cuda.is_initialized()
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
    deps = [
        *sorted(R.glob("*.py")),
        "research/visual_dialogue/common.py",
        "research/ink_span/study.py",
        "equisymbol/side_predictor.py",
        "equisymbol/side_camera.py",
        "equisymbol/chain_camera.py",
        "equisymbol/reading_chain.py",
        "equisymbol/visual_grid.py",
        "tests/test_two_sided_ink.py",
        "research/formal/SidePredictor.lean",
        c.check(A / "protocol.md", PLAN),
        A / "kernel.json",
        c.check(c.BASE / "reading-chain/fit.json", GRAPH),
        c.check(c.BASE / "reading-chain/check.json", CHECK),
        c.check(c.BASE / "story-layout/source.json", STORY),
        c.check(c.BASE / "story-layout/check.json", STORY_CHECK),
        c.check(c.BASE / "surprising-ink/train-data.json", CORPUS),
        *more,
    ]
    return t, c.pins(list(dict.fromkeys(map(str, deps))))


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
    size = sum(q.stat().st_size for q in W.rglob("*") if q.is_file())
    assert size < 10 << 30 and cost["wall_s"] < 10800
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=size, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
