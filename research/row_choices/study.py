"""Integrity and resource limits for the paired-question comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "afb92975d2f56a6341f52ac485ad1d03f553782324672df53c8637a5f7fe849d"
NAME = "row-choices"
A, W = c.BASE / NAME, c.HOME / NAME
R = Path("research/row_choices")
SEED = 30270632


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
    assert not path(stage).exists() and int(c.cost(t)["memory.max"]) <= 12 << 30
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
            min(0.9, (18 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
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
        assert meter["allocated"] < 18 << 30
        fields["board"] = meter
    c.verify(b)
    cost = c.cost(t)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert (
        __import__("shutil").disk_usage(".").free >= 48 << 30
        and size < 2 << 30
        and cost["memory.swap.peak"] == "0"
        and cost["wall_s"] < 7200
    )
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


FIT = "add45a35eb22139913a34bf47b7b1ab1cbd5d5740e3f35adb5ac02c72eb75358"
LENS = "a45b2567195312d02d163d975b3788dc5bd570e526e277ea319605454065820d"
OLD = "eda99c37b64d9e3af0afbb51c9d6135ec9b86a9e61093a85f34950ab5232c3ee"
ANSWERS = "d1e9bc6cc214681cf4009cb915c4410a5e22f1251e61c0aec9a2d2d601547c47"
SCORE = "d7b79d17889ef715159037a5bd0fe3e534e0bdda949fe1103b9ed34f5fba5b06"


def follow(name, pin):
    doc = read(name, pin)
    for k in doc["files"]:
        file(doc, k)
    return doc
