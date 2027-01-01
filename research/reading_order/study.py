"""Keep the public measurements separate from the original pictured XQuAD packets."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.following_ink import study as fitted

NAME = "reading-order"
A, W = c.BASE / NAME, c.HOME / NAME
R, E = Path("research/reading_order"), Path("equisymbol/reading_order")
PLAN = "3aa77bf0e27d2318e583581b9baaf59de11a8d0e70e3b0ad73daf25c64426f2b"
SEED = 30270301
PATHS = ("page", "quote", "english", "published")
READER = "1e7e5847dcca7d3600f60b22fadab7a1adf549ee148b7825f718d85dc3736481"


def path(k):
    return A / (k + ".json")


def read(k, pin):
    d = c.read(path(k), pin)
    assert (
        d["verified"]
        and d["stage"] == k
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def begin(k, *paths, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(k).exists() and int(c.cost(t)["memory.max"]) <= 12 << 30
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.is_dir()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    if gpu:
        import torch

        assert (
            not torch.cuda.is_initialized()
            and torch.cuda.device_count() == 1
            and "4090" in torch.cuda.get_device_name(0)
        )
        torch.cuda.set_per_process_memory_fraction(
            min(0.9, (22 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "__init__.py",
            R / "study.py",
            fitted.R / "study.py",
            "research/visual_dialogue/common.py",
            "research/vision_paths.py",
            "research/ink_span/study.py",
            *paths,
        ]
    )


def finish(k, t, b, *, board=None, **data):
    if board is not None:
        energy = fitted.earlier.energy.measure(board)
        assert energy["allocated"] < 22 << 30
        data["board"] = energy
    c.verify(b)
    cost = c.cost(t)
    storage = sum(f.stat().st_size for f in W.rglob("*") if f.is_file())
    assert (
        cost["memory.swap.peak"] == "0"
        and cost["wall_s"] < 170 * 60
        and storage < 3 << 30
    )
    digest = c.save(
        path(k),
        dict(stage=k, verified=True, bindings=b, cost=cost, storage=storage, **data),
    )
    read(k, digest)
    print(k, digest, flush=True)
