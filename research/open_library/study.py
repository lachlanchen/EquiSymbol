from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.glyph_citations import study as prior

W = c.HOME / "open-library"
A = c.BASE / "open-library"
R = Path("research/open_library")
PLAN = "00a67f1a07ec9bf8ed281265c3600247bf12553544537226b074ed694ae4fa1e"


def path(name):
    return A / f"{name}.json"


def begin(name, gpu=False):
    start = c.start()
    if gpu != (os.getenv("CUDA_VISIBLE_DEVICES") == "0"):
        raise ValueError("Wrong stage")
    if path(name).exists():
        raise FileExistsError(name)
    c.check(A / "protocol.md", PLAN)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    return start


def bind(*extra):
    return prior.bind(
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        R / "write.py",
        c.M / "reading_edition.py",
        c.M / "entry_vision.py",
        prior.R / "write.py",
        c.R / "responses.py",
        c.R / "device.py",
        "equisymbol/visible_prefix.py",
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/print_run.py",
        *extra,
    )


def read(name, pin):
    if not pin:
        raise ValueError("Missing external pin")
    x = c.read(path(name), pin)
    if x["stage"] != name or x["bindings"][str(A / "protocol.md")] != PLAN:
        raise ValueError(name)
    c.verify(x["bindings"])
    return x


def publish(name, start, bound, **data):
    c.verify(bound)
    h = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(start), **data))
    print(name, h, round(c.cost(start)["wall_s"], 3), flush=True)
