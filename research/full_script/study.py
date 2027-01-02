"""One working tree for the shared-table comparison."""

from pathlib import Path
import os

from research.answer_runs import study as previous, emit
from research.visual_dialogue import common as c

NAME = "full-script"
A, W = c.BASE / NAME, c.HOME / NAME
R = Path("research/full_script")
E = Path("equisymbol/full_script")
PROTOCOL = "3432087a26fbe3bed6fa3034edd91b62c186ecaa7f3b1ca0ddcd13b1f5ebed21"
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
    assert cost["wall_s"] < 7200 and cost["memory.swap.peak"] == "0" and size < 2 << 30
    pin = c.save(
        path(name),
        dict(stage=name, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(name, pin)
    print(name, pin, flush=True)
