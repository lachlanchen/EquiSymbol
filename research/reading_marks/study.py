"""Integrity and resource limits for the interleaved-mark comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "75388c31b4cfc526d87a18d7dbee275ff5d026d8a2b1991250beaf0f112cd383"
NAME = "reading-marks"
A, W = c.BASE / NAME, c.HOME / NAME
E = Path("equisymbol/reading_marks")
R = Path("research/reading_marks")
SEED = 30270633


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
            min(0.9, (16 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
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
            E / "__init__.py",
            E / "field.py",
            "equisymbol/phrase_runs.cpp",
            "equisymbol/phrase_runs.py",
            "equisymbol/phrase_reader.py",
            "equisymbol/paired_stream.py",
            "equisymbol/letter_parts/port.py",
            "equisymbol/letter_parts/marks.py",
            "equisymbol/open_reading/observations.py",
            "radial/stream_attention_transfer.py",
            "radial/stream_folio.py",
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
        assert meter["allocated"] < 16 << 30
        fields["board"] = meter
    c.verify(b)
    cost = c.cost(t)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert (
        __import__("shutil").disk_usage(".").free >= 48 << 30
        and size < 3 << 30
        and cost["memory.swap.peak"] == "0"
        and cost["wall_s"] < 7200
    )
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


PARENT = "add45a35eb22139913a34bf47b7b1ab1cbd5d5740e3f35adb5ac02c72eb75358"
PAIRS = "d4080424ec1891cae03c59f6ec09b7d2a6b8c554e3214c71530fc03f5f2cdffb"
PREVIOUS = "3be1ba3b3e9a6b8431210d141d50ffb0f39c386df9a59272e9511333522d5b6d"
PRINTS = "2476e8fcc5db1802500f395c798d7e2634eca28434496bb0bf4ea680b33e0421"
LABELS = ("prior", "words", "mixed")
