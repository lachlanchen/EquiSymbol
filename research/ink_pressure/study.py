"""Experiment invariants, hardware budget and dependency verification."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "ink-pressure"
R = Path("research/ink_pressure")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "3440e22adcc50ce35f8391a44f78ca25732ddb1dca6faa28506748b0362d8e2a"
STOCK = "1bb68b095dd70948de163d0c0079999d9363963518c7dceefd83d1da5f17d16e"
DRAWINGS_INK = "b6583cd52ee89acd59713c966f9d20862b91289e69513d614209bff797ad1795"
DRAWINGS = "5dae116d4bf9ee925ce4bc5abd67c9acfc9482aced13b6b937cd1a7c11c1ee52"
GLASS = "30a4acc817a7b6d5f974cbf5c09a488ee199b6b9949afd7e6e22ddb3e2b60538"
ARCHIVE = "73f4fccfa84c4ba01d96fb04b7924bd1b0a9bb80699dc1919f987101dff61abc"
RECOUNT = "e2836a9a0e3dc6f8bc7bacb45e8c68857eb5ade57d95a1ea3ee0abb31fda370f"
SEED = 30270427
SESSIONS = ("hands", "pressure", "predict")
ARMS = SESSIONS[1:]


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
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
            c.check(c.BASE / "local-glance/centres.json", DRAWINGS),
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        v = energy.measure(board)
        assert v["allocated"] < 23 << 30
        values["board"] = v
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 5 << 30 and cost["wall_s"] < 10800
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
