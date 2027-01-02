"""Separate local screens and releases. One receipt per sealed stage."""

import os
from pathlib import Path

from research.answer_runs import study as question
from research.visual_dialogue import common as c


NAME = "column-reading"
A, W = c.BASE / NAME, c.HOME / NAME
R, E = Path("research/column_reading"), Path("equisymbol/column_reading")
PROTOCOL = "0b6f966a012212634aefa5e786c041cca630779c6f039df5b9134b78a0c6e6de"
COURSE = "eaece8e022fecebe38912903b911574d81e1bd76442bb510643bc93aac2cb2ee"
DIRECTORY = "edd6787a74c125772d92ceac24d102e64962a18b17463d7b1edae2e4f8b7a93b"
APP = "1e7e5847dcca7d3600f60b22fadab7a1adf549ee148b7825f718d85dc3736481"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 14 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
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
        torch.cuda.set_per_process_memory_fraction(
            min(0.9, (18 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
    return t, c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            question.R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PROTOCOL),
            *more,
        ]
    )


def read(stage, pin):
    doc = c.read(path(stage), pin)
    assert doc["stage"] == stage and doc["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(doc["bindings"])
    return doc


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def rows(doc, key):
    return c.consume(W / key, doc["files"][key])


def finish(stage, t, b, *, board=None, **observed):
    if board is not None:
        z = question.earlier.energy.measure(board)
        assert z["allocated"] < 22 << 30
        observed["board"] = z
    c.verify(b)
    usage = c.cost(t)
    assert usage["memory.swap.peak"] == "0" and usage["wall_s"] < 3600
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 2 << 30
    pin = c.save(
        path(stage),
        dict(
            stage=stage,
            bindings=b,
            cost=usage,
            storage=total,
            verified=True,
            **observed,
        ),
    )
    print(stage, pin, flush=True)
