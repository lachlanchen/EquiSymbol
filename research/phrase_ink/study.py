"""Single-board audit of choices in an alphabet of pictured runs."""

from research.following_ink import study as old
from research.ink_translation import study as initial
from research.open_reading import study as earlier
from research.visual_dialogue import common as c
import os
from pathlib import Path

NAME = "phrase-ink"
A, W = c.BASE / NAME, c.HOME / NAME
E, R = Path("equisymbol/phrase_ink"), Path("research/phrase_ink")
PLAN = "27b232925bfcab3f2d8e8e40d5850d2aa41c970292747a0aba553d76a4c53f2c"
METHOD = "3d87da288b4da4e2654089f86cb9b2eecf94a32a5bde3ae472eac45454c07a57"
SEED = 30270306
ARCHIVES = {
    "bank": "b6ced20898046b64ed72636ccd5592c561d01d78590f3c9b1941ba345256dd7c",
    "reservation": "bc14e9b39c6191da055bf230eb7c892a7d07ee13fd582a4d55c0c841f432a729",
    "course": "1af1a12d5a50bc59b443f1cb822164599a2808dee8ae17e8a863266211f54923",
    "preflight": "159ac59a858436c9bdc5c99b5168f760edd1f4baf05a0362570904b5eb48a771",
    "fit": "9143c54fd84d7ab5a8a8772f573f57985b0b220900cd7b678d106ca8bbdbe735",
    "camera": "3369126b0d29788785f2f2dbf60553c5918ab28f852fe1cd1e0e66fd16b2641b",
    "outputs": "df7789ebe81f05f97db0a947e855f0bda8b6de1ba75b3b06f4be5c33b6f06aac",
    "verification": "50396380252e3e44c1a10ea6052611564186985950a833bf2ad7f4254a9a01b0",
    "ballot": "e694cabea9a7e5251ca7756b18abba800c6c2ef02c5d744c626e4e47f3f1d447",
    "score": "bfffcce44937b150eeed334462608175eb18f9e9333dd8c65d27fa054a9f6245",
    "audit": "46b5a5a6b5ce2509dca90171cc62c8d0db83b08346fe7226e3e20c32dd789b3e",
    "browser": "7ec51c1d61ffb5ffcce359e6c7cdaff5227283820c9aea13d654a5e81061d490",
}
CODE = [
    old.R / "study.py",
    old.R / "__init__.py",
    old.E / "__init__.py",
    old.E / "model.py",
    old.E / "runs.py",
    initial.E / "addresses.py",
    initial.E / "reading.py",
    *old.CODE,
]


def prior(k):
    return old.read(k, ARCHIVES[k])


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
            c.check(A / "training.md", METHOD),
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
    assert storage < 4 << 30 and cost["wall_s"] < (240 if stage == "fit" else 180) * 60
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)
