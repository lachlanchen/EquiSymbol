"""Archive integrity and resource envelope for the pictured conversation crossover."""

import os
from pathlib import Path
from research.turn_memory import study as tm
from research.turn_memory.study import c
from research.ink_span import study as energy

A = c.BASE / "photographed-turns"
W = c.HOME / A.name
R = Path("research/photographed_turns")
PLAN = "d1f40190942313f555a7f96307f2da08ff674d532e285a522b7a974c8a07b2b0"
MOTION = "1e315649da193569170d8e36c382225e994cd2ab254fbe53b1249ff6f62dac85"
CONTROL = "e7d9db406f2a5c76c2fa0aa24890820449b8c7d8758b294f7c01f69758d6b12e"
ARMS = ("regions", "page", "question", "lines", "displaced", "keyboard")
GROUPS = ("archive", "remaining")
SEED = 30270137


def path(key):
    return A / (key + ".json")


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def read(key, pin):
    doc = c.read(path(key), pin)
    assert doc["stage"] == key and doc["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    for name in doc.get("files", {}):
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
        torch.cuda.set_per_process_memory_fraction(0.92, 0)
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
            c.check(tm.path("release"), MOTION),
            c.check(tm.path("read-motion"), CONTROL),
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
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(path(key), dict(stage=key, cost=cost, bindings=b, **values))
    read(key, pin)
    print(key, pin, flush=True)
