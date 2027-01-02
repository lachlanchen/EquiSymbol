"""Integrity and resource limits for the mixed-quote comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "791cd6b9db86166e169278176abd4cde96ed5dbcceb1019fa1d9e83e201cfb87"
METHOD = "12e9453817ab58d822ed613a198f3c1fd513dc8d8bc19a50881b61349dc77e20"
NAME = "mixed-quotes"
A, W = c.BASE / NAME, c.HOME / NAME
E = Path("equisymbol/mixed_quotes")
R = Path("research/mixed_quotes")
SEED = 30270517


def path(name):
    return A / (name + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        W.is_dir()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert not path(stage).exists() and int(c.cost(t)["memory.max"]) <= 14 << 30
    assert len(os.sched_getaffinity(0)) == 1 and os.getenv(
        "CUDA_VISIBLE_DEVICES", ""
    ) in (("0",) if gpu else ("", "-1"))
    if gpu:
        import torch

        assert not torch.cuda.is_initialized()
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(
            min(0.9, (19 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
            c.check(A / "method.md", METHOD),
            E / "choice.py",
            E / "script.py",
            R / "learn.py",
            E / "__init__.py",
            "research/visual_dialogue/common.py",
            *files,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def rows(doc, key):
    import gzip
    import json

    with gzip.open(file(doc, key)) as f:
        for line in f:
            yield json.loads(line)


def finish(stage, t, b, *, board=None, **fields):
    if board is not None:
        from research.answer_runs import study as first

        meter = first.earlier.energy.measure(board)
        assert meter["allocated"] < 20 << 30
        fields["board"] = meter
    c.verify(b)
    cost = c.cost(t)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert size < 2 << 30 and cost["memory.swap.peak"] == "0" and cost["wall_s"] < 7200
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


M = Path("equisymbol")
MATERIAL = "37457def0c0ad0f86ab186d765945343bf89b46a0585dcbe3d1cd30033485c7d"
CASES = "22c301acdbe3802e1cbc49c6f8343cf850c76059811e9ca7ca4ce92d8ddf082a"
