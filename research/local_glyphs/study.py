"""Bind the inherited vocabulary, intake, cost and data access."""

from pathlib import Path
import os
from research.following_ink import study as fi
from research.visual_dialogue import common as c

NAME = "local-glyphs"
R, E = Path("research/local_glyphs"), Path("equisymbol/local_glyphs")
A, W = c.BASE / NAME, c.HOME / NAME
CENSUS = "b5aaecc11788415267a9e301852654b69e897c348f7ef00ef06df897f0b0a189"


def path(stage):
    return A / (stage + ".json")


def read(stage, digest):
    x = c.read(path(stage), digest)
    assert (
        x["stage"] == stage
        and x["verified"]
        and x["bindings"][str(A / "sources.md")] == CENSUS
    )
    c.verify(x["bindings"])
    return x


def file(x, label):
    return c.check(W / label, x["files"][label])


def rows(x, label):
    return c.consume(W / label, x["files"][label])


def begin(stage, *more, gpu=False, limit=8):
    t = c.start()
    assert not path(stage).exists() and int(c.cost(t)["memory.max"]) <= limit << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert (
        W.is_dir()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    if gpu:
        import torch

        assert (
            not torch.cuda.is_initialized()
            and torch.cuda.device_count() == 1
            and "4090" in torch.cuda.get_device_name(0)
        )
        torch.cuda.set_per_process_memory_fraction(
            min(0.93, (22 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
    b = c.pins(
        [
            c.check(A / "sources.md", CENSUS),
            E / "__init__.py",
            E / "symbols.py",
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/vision_paths.py",
            fi.R / "study.py",
            *fi.initial.CODE,
            *more,
        ]
    )
    return t, b


def finish(stage, t, b, *, board=None, **data):
    if board is not None:
        mark = fi.earlier.energy.measure(board)
        assert mark["allocated"] < 22 << 30
        data["board"] = mark
    c.verify(b)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    cost = c.cost(t)
    assert (
        cost["memory.swap.peak"] == "0"
        and cost["wall_s"] < 170 * 60
        and storage < 4 << 30
    )
    key = c.save(
        path(stage),
        dict(
            stage=stage, verified=True, bindings=b, storage=storage, cost=cost, **data
        ),
    )
    read(stage, key)
    print(stage, key, flush=True)
