"""Cost and source pins for two views of a movie plot."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.ink_span import study as energy

A = c.BASE / "parallel-stories"
W = c.HOME / "parallel-stories"
R = Path("research/parallel_stories")
PLAN = "20cfc92cefb957a47eb899a3dae548982768b0406744824b25e9c13793238d32"
SOURCE = "f8520942ea5e98e135e1eae0f6851db86d3407d9"
DATA = {
    "SelfRC": "003bc7f551041cbdbc433276cffbebf02a743d58e7d295b990c66bb643c75ffa",
    "ParaphraseRC": "6d49a1ace1cebe7c73063551e91548725c75db505e1ada58af81c0e1dd21fe60",
}
ENROLL = "reserve/input.jsonl.gz"
GOLD = "reserve/labels.jsonl.gz"
FRAMES = "reserve/frames.jsonl.gz"
INK = "reserve/pictures.zip"


def path(key):
    return A / (key + ".json")


def start(key, *deps, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert (
        not path(key).exists()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    pins = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            *deps,
        ]
    )
    card = None
    if gpu:
        import torch

        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
        )
        torch.cuda.set_per_process_memory_fraction(0.92, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        card = energy.energy()
    else:
        assert not os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return t, pins, card


def read(key, pin, *, gold=False):
    doc = c.read(path(key), pin)
    assert doc["stage"] == key and doc["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    for name, x in doc.get("files", {}).items():
        if gold or name != GOLD:
            c.check(W / name, x)
    return doc


def finish(key, start, **fields):
    t, pins, dev = start
    if dev:
        fields["board"] = energy.measure(dev)
        assert fields["board"]["allocated"] < 23 << 30
    usage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert usage < 2 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    c.verify(pins)
    digest = c.save(
        path(key), dict(stage=key, bindings=pins, bytes=usage, cost=cost, **fields)
    )
    read(key, digest)
    print(key, digest, flush=True)
