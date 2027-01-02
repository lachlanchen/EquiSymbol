"""Release validation in a single browser process and the installed CPU eye."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.answer_runs import study as base

NAME = "pictured-reading"
A, W = c.BASE / NAME, c.HOME / NAME
R, E = Path("research/pictured_reading"), Path("equisymbol/pictured_reading")
PLAN = "71fca64df47d99c4449255e2f5924e8997705dd032a29016b9b2d9755d04c4a4"
BIND = [
    *(
        E / name
        for name in (
            "__init__.py",
            "release.py",
            "desk.py",
            "server.py",
            "cli.py",
            "map.js",
            "map.css",
        )
    ),
    R / "__init__.py",
    R / "study.py",
    "tools/ilm-reading-map",
]


def path(stage):
    return A / (stage + ".json")


def begin(stage, *inputs):
    import torch

    start = c.start()
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        not path(stage).exists()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    assert int(c.cost(start)["memory.max"]) <= 14 << 30
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and not torch.cuda.is_initialized()
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(
        min(0.9, (20 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    return start, c.pins(
        [
            *BIND,
            c.check(A / "protocol.md", PLAN),
            "research/visual_dialogue/common.py",
            *inputs,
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


def finish(stage, t, b, board, **fields):
    meter = base.earlier.energy.measure(board)
    assert meter["allocated"] < 22 << 30
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 7200
    pin = c.save(
        path(stage),
        dict(verified=True, bindings=b, stage=stage, cost=cost, board=meter, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)
