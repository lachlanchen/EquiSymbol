"""Archive integrity and resource envelope for the ink continuation study."""

import os
from pathlib import Path
from research.turn_memory import study as tm
from research.turn_memory.study import c
from research.ink_span import study as energy

A = c.BASE / "continuing-ink"
W = c.HOME / A.name
R = Path("research/continuing_ink")
PLAN = "68ed8a2ed2d3fe8756fcf274033217d8551ccd47a72d23257cc5e0d27637006c"
ROOT = "32bb37036f22d047df0d1a10bda3b7b41711b46c6385c4a370596a6c604919cf"
TRAIN = "d7dc9e7d80e17e9483f68ea8a871ed9a64982f081793a760797db3a5db757074"
ARMS = ("root", "restart", "continue", "off")
GROUPS = ("val", "test", "earlier")
SEED = 30270138
MAXIMUM = 192
SECRET = "sources/answers.jsonl.gz"


def records(doc, key):
    return c.consume(W / key, doc["files"][key])


def path(key):
    return A / (key + ".json")


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def read(key, pin):
    doc = c.read(path(key), pin)
    assert doc["stage"] == key and doc["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    for name in doc.get("files", {}):
        if name != SECRET:
            file(doc, name)
    return doc


def start(key, *paths, gpu=False):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert not path(key).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    card = None
    if gpu:
        import torch

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
        torch.set_per_process_memory_fraction(0.92, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        card = energy.energy()
    else:
        assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    b = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            c.check(c.BASE / "marked-evidence/release.json", ROOT),
            c.check(tm.path("course"), TRAIN),
            R / "study.py",
            R / "__init__.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            tm.R / "study.py",
            *paths,
        ]
    )
    return t, b, card


def finish(key, start, **values):
    t, b, board = start
    if board is not None:
        values["board"] = energy.measure(board)
        assert values["board"]["allocated"] < 23 << 30
    c.verify(b)
    assert sum(p.stat().st_size for p in W.rglob("*") if p.is_file()) < 12 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(path(key), dict(stage=key, cost=cost, bindings=b, **values))
    read(key, pin)
    print(key, pin, flush=True)
