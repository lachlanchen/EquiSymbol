from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "shared-writing"
R = Path("research/shared_writing")
M = c.M / "shared_writing.py"
W = c.HOME / "shared-writing"
PROTOCOL = "cdadd08c521adb0285b76a5712716ff2f35dac3f3dff03872750386540d56fc3"


def path(name):
    return A / (name + ".json")


def bind(*more):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            R / "__init__.py",
            R / "study.py",
            c.M / "continuous.py",
            c.M / "flow.py",
            c.M / "surface.py",
            c.M / "session.py",
            c.M / "network.py",
            c.M / "sightline_session.py",
            "research/reading_field/study.py",
            "research/stream_runtime.py",
            *more,
        ]
    )


def begin(name, gpu=False):
    start = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(start)["memory.max"]) <= (20 if gpu else 12) << 30
    if path(name).exists():
        raise FileExistsError(path(name))
    c.check(A / "protocol.md", PROTOCOL)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    return start


def read(name, pin):
    if not pin:
        raise ValueError("An independent stage digest is required")
    row = c.read(path(name), pin)
    assert row["stage"] == name and row["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(row["bindings"])
    return row


def publish(name, start, bound, **values):
    c.verify(bound)
    out = dict(stage=name, bindings=bound, cost=c.cost(start), **values)
    h = c.save(path(name), out)
    print(name, h, round(out["cost"]["wall_s"], 3), flush=True)
