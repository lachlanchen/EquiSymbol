"""Experiment invariants, hardware budget and dependency verification."""

import os
from pathlib import Path

from research.open_reading import study as old
from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "evidence-pass"
R = Path("research/evidence_pass")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "711d567d8f210ffd2898dde5cbed2e69bfec8fda17316cf812091112d7299693"

SEED = 30270217
E = Path("equisymbol/evidence_pass")
EXPORTED = "eda99c37b64d9e3af0afbb51c9d6135ec9b86a9e61093a85f34950ab5232c3ee"
RELEASE = "0937ba9850e7cc8f9d817ddd246a62c2d9ba1a7375fee674bc5218914e7f0321"
CONTROL = "d7b79d17889ef715159037a5bd0fe3e534e0bdda949fe1103b9ed34f5fba5b06"
SUBJECTS = ("en", "zh", "external")
ORIGINS = ("en", "zh")
PAGES = "8ee4f9de7b8b79d5c4d902a0759af3e9ac684a0c078a649e642870ff309a3cdf"
OLD_OUTPUT = "d1e9bc6cc214681cf4009cb915c4410a5e22f1251e61c0aec9a2d2d601547c47"
L = Path("models/glyph-stream")
TILES = (L / "tiles/manifest.json", L / "tiles/palette.bin", L / "bytes.json")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 12 << 30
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
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(A / "protocol.md", PLAN),
            E / "__init__.py",
            old.R / "study.py",
            c.check(old.path("export"), EXPORTED),
            c.check(old.path("python"), RELEASE),
            c.check(old.path("score"), CONTROL),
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
        assert v["allocated"] < 22 << 30
        values["board"] = v
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 9 << 30 and cost["wall_s"] < 179 * 60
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
