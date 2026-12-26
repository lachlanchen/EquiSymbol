"""Immutable inputs and bounded owners for an adaptive physical writer."""

from pathlib import Path
import os
from equisymbol.visual_dialogue import writing_span as span
from research.reading_rotation import study as rotation
from research.visual_dialogue import common as c

A = c.BASE / "writing-span"
R = Path("research/writing_span")
W = c.HOME / "writing-span"
M = c.M / "writing_span.py"
LEAN = Path("research/formal/WritingSpan.lean")
PROTOCOL = "0169c76be0d65c4c0a4b15da1041da6f2824cf096732d85eb6deddf0529e6f03"
THEORY = "43d89979c38f8e4391cf5c3708e7b1d58a07c415927176cac165ae470dbe507d"
PROOF = "33ec0549f62aa1b70b332b3516e64617643ca8cd4e3a07c06d33c1d1852f3bfc"


def path(name):
    return A / (name + ".json")


def trained(key):
    if key not in span.FORECASTS:
        raise ValueError("Unknown forecast")
    return span.ROOT / (key + ".safetensors")


def begin(name, gpu=False):
    t = c.start()
    visibility = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if (gpu and visibility != "0") or (not gpu and visibility not in ("", "-1")):
        raise RuntimeError("Unexpected visible GPU")
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Missing host limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private working directory required")
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "theory.md", THEORY)
    proof = c.read(A / "proof.json", PROOF)["modules"][str(LEAN)]
    assert proof["count"] == 11
    c.check(LEAN, proof["source"])
    return t


def bind(*more):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            A / "proof.json",
            A / "theory.md",
            LEAN,
            M,
            R / "__init__.py",
            R / "study.py",
            rotation.M,
            rotation.R / "study.py",
            c.M / "reading_gain.py",
            *more,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("Missing stage hash")
    result = c.read(path(name), pin)
    assert (
        result["stage"] == name
        and result["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(result["bindings"])
    return result


def publish(name, t, bindings, **out):
    c.verify(bindings)
    pin = c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=bindings, **out))
    print(name, pin, round(c.cost(t)["wall_s"], 2), flush=True)
