"""Recover answers from short natural questions using one continuation."""

from pathlib import Path
import os

from research.answer_runs import study as previous, emit
from research.visual_dialogue import common as c

NAME = "authentic-questions"
A, W = c.BASE / NAME, c.HOME / NAME
R = Path("research/authentic_questions")
E = Path("equisymbol/full_script")
PROTOCOL = "9c2c9f46034767507686da1920ec9fb87fdf2f4bd5f021ac9fdd3d4ebab61997"
SEED = 30270430
RESTORE = "7a1322bf57b7cf39f51987c1f90e82a40a7a09b135c670b233b70a2b03ee525c"
CAMERA = "85d01b749e8b9f3eae1a1cd06e6955c2f4dd17e68044c6196300b686edca7cb3"
COURSE = "eaece8e022fecebe38912903b911574d81e1bd76442bb510643bc93aac2cb2ee"
DIRECTORY = "2b176324f9b4b8a5cbccc6578970f2deb496267d987ea6872254df40dbeea15d"
FIRST = "e667e294ca940d4a0882c214ecbc83773346973e6e2efeba5aa4077a2affed5b"
FILES = [
    *emit.CODE,
    *(R / k for k in ["__init__.py", "study.py"]),
    *(E / k for k in ["__init__.py", "alphabet.py", "model.py"]),
    previous.E / "release.py",
    "equisymbol/coherent_reading/installation.py",
    "equisymbol/coherent_reading/restore.py",
    "equisymbol/coherent_reading/bundle.py",
    "radial/ilm/tokens.py",
    "research/visual_dialogue/common.py",
]


def path(name):
    return A / (name + ".json")


def begin(name, *more, gpu=False):
    start = c.start()
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        not path(name).exists()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
        and W.stat().st_uid == os.getuid()
    )
    assert int(c.cost(start)["memory.max"]) <= 14 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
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
    return start, c.pins([*FILES, c.check(A / "protocol.md", PROTOCOL), *more])


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def read(k, pin):
    doc = c.read(path(k), pin)
    assert (
        doc["verified"]
        and doc["stage"] == k
        and doc["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(doc["bindings"])
    return doc


def finish(name, t, b, *, board=None, **fields):
    if board is not None:
        energy = previous.earlier.energy.measure(board)
        assert energy["allocated"] < 22 << 30
        fields["board"] = energy
    c.verify(b)
    cost = c.cost(t)
    size = sum(f.stat().st_size for f in W.rglob("*") if f.is_file())
    assert cost["wall_s"] < 10800 and cost["memory.swap.peak"] == "0" and size < 3 << 30
    pin = c.save(
        path(name),
        dict(stage=name, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(name, pin)
    print(name, pin, flush=True)
