"""One previously frozen reader, measured on the question alone."""

import os
from pathlib import Path
from research.visual_dialogue import common as c


A = c.BASE / "when-to-read"
R = Path("research/when_to_read")
W = c.HOME / "when-to-read"
PROTOCOL = "a8aa54f1a005177e54fc9f2c001c2a0da6478a67e7669e6ab171fd2edcf6ce95"
MODULE = c.M / "reference_action.py"
SOURCES = W / "requests.jsonl.gz"
TARGETS = W / "actions.jsonl.gz"
IMAGES = W / "requests.zip"
RAW = W / "decisions.jsonl.gz"


def path(name):
    return A / (name + ".json")


def begin(stage, gpu=False):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PROTOCOL)
    if path(stage).exists():
        raise FileExistsError(stage)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Need private output")
    return tick


def bind(*files):
    return c.common() | c.pins(
        [A / "protocol.md", R / "__init__.py", R / "study.py", *files]
    )


def read(stage, pin):
    if not pin:
        raise ValueError("Supply an external receipt")
    info = c.read(path(stage), pin)
    assert (
        info["stage"] == stage and info["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(info["bindings"])
    return info


def publish(name, tick, b, **values):
    c.verify(b)
    pin = c.save(path(name), dict(stage=name, bindings=b, cost=c.cost(tick), **values))
    print(name, pin, round(c.cost(tick)["wall_s"], 3), flush=True)
