"""Integrity and resource limits for the visible calculation vote."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "c236d5b7e49830a8a05d8d79938a6e009c01984a6b9af51f2139156a879ce42d"
NAME = "calculation-paths"
A, W = c.BASE / NAME, c.HOME / NAME
E = Path("equisymbol/calculation_paths")
R = Path("research/calculation_paths")
SEED = 30270601
COUNT = 1969
LANGS = ("main", "symbolic", "zh")
WEIGHT = "0edd24b4da92ffd76f870b0bdd25f8b4f8e9f2df5097c2e47803bbccf0b14114"
COHORT = "a9286cd42c0234a6571fc0b4e62e86e504ebec1e81f93e80d0204a82a5677d6c"
COURSE = "2c2ea6e8f521122874594630168786f05cae6f0ae2afed6a485b7666ab5439a2"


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
            E / "choice.py",
            E / "runtime.py",
            "research/written_numbers/study.py",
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
        assert meter["allocated"] <= 20 << 30
        fields["board"] = meter
    c.verify(b)
    cost = c.cost(t)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert size < 4 << 30 and cost["memory.swap.peak"] == "0" and cost["wall_s"] < 10800
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)
