"""Address the registered cameras, masks, weights and held endpoints independently."""

import os
from pathlib import Path
from research.coherent_reading import study as camera
from research.reading_order import study as xq
from research.phrase_ink import study as ph
from research.open_reading import study as earlier
from research.visual_dialogue import common as c

NAME = "answer-runs"
A, W = c.BASE / NAME, c.HOME / NAME
E, R = Path("equisymbol/answer_runs"), Path("research/answer_runs")
PLAN = "da0e7070154c3b0c20e768e21d3b014b083f172bb24c28e6479ecb3f3724efc2"
SEED = 30270308
IDENTITY = {
    "camera": "1e7e5847dcca7d3600f60b22fadab7a1adf549ee148b7825f718d85dc3736481",
    "control": "6ab75dd9e452e6f710f4e21d253907a9f9d6adfddcfe8965a3c39fe4f27c0e2b",
    "control_score": "c68f81a529b107fcc270756fa3d7a85a08c90f40e422d467f0cc76e2279ed213",
    "xquad": "3b893d2a32637edafae7e092b1fe90c5d151a4c8ffdfc59d3d5daa90fbc013a5",
    "bank": "187183e2dc401215bd54b2118d759e3a42f783baf0c134d8974cfd2ee88e57e9",
}
CODE = [
    ph.R / "study.py",
    camera.R / "study.py",
    xq.R / "study.py",
    "research/visual_dialogue/common.py",
]


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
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
        torch.cuda.set_per_process_memory_fraction(
            min(0.935, (22 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/vision_paths.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            earlier.R / "study.py",
            c.check(A / "protocol.md", PLAN),
            *CODE,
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


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        measured = earlier.energy.measure(board)
        assert measured["allocated"] < 22 << 30
        values["board"] = measured
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 5 << 30 and cost["wall_s"] < 240 * 60
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)
