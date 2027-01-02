"""Integrity and resource limits for the direct question comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "334af9533d08ebdfaceec2b963cebcff9897137fa68031b60675ec31cee18e10"
NAME = "paired-questions"
A, W = c.BASE / NAME, c.HOME / NAME
E = Path("equisymbol/direct_questions")
R = Path("research/paired_questions")
SEED = 30270605
GROUPS = 256
LANGS = ("en", "zh_cn", "zh_tw")
COUNT = GROUPS * len(LANGS)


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
            min(0.9, (20 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
            "equisymbol/answer_runs/tape.py",
            "equisymbol/ink_translation/addresses.py",
            "equisymbol/paired_stream.py",
            "equisymbol/phrase_ink/alphabet.py",
            "equisymbol/phrase_ink/write.py",
            E / "forms.py",
            E / "__init__.py",
            "equisymbol/written_numbers/forms.py",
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
    assert size < 3 << 30 and cost["memory.swap.peak"] == "0" and cost["wall_s"] < 7200
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


OLD = "52fdb412917699fbfd7b079ac07bd6f21b09cd0c418d41d2ddbf4b6539851484"
CHECK = "d2527e3ded93623b2c3d63f999313340aae72ce51c85c9dd554c9b7b939abb10"
