"""Integrity and resource accounting shared by the transport experiment."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from equisymbol.visual_dialogue.ink_transport import FITS

A = c.BASE / "ink-transport"
R = Path("research/ink_transport")
M = c.M / "ink_transport.py"
MODEL = Path("models/glyph-stream/ink-transport")
W = Path.home() / ".cache/equisymbol/ink-transport"
PRIVATE = W / "moments.safetensors"
PROTOCOL = "470d78c6b653c70532113121256e3e01d6ef45bbbb05b8830db109003c1735a5"
PROOF = "8c6f8e1c0bca575142e3408d6bc6ee9ea3d58867de8d1dfb11f3a11211e32b3a"
THEORY = "2279e1f5d1e591640486eed06c072bbbfb5ebe9bb81b6d7e0804c4a72a5bf4e6"
LEAN = Path("research/formal/InkTransport.lean")


def trained(arm):
    if arm not in FITS:
        raise ValueError("Select a registered correction")
    return MODEL / (arm + ".safetensors")


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(start)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("CPU-only job with bounded RAM required")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private work directory required")
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "theory.md", THEORY)
    proof = c.read(A / "proof.json", PROOF)["modules"][str(LEAN)]
    c.check(LEAN, proof["source"])
    assert proof["count"] == 22
    return start


def bind(*more):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            A / "theory.md",
            A / "proof.json",
            LEAN,
            M,
            R / "__init__.py",
            R / "study.py",
            *more,
        ]
    )


def read(name, sha):
    if not sha:
        raise ValueError("A completed receipt digest is required")
    rec = c.read(path(name), sha)
    if rec["name"] != name or rec["bindings"][str(A / "protocol.md")] != PROTOCOL:
        raise ValueError("Prior stage mismatch")
    c.verify(rec["bindings"])
    return rec


def publish(name, start, bindings, **data):
    c.verify(bindings)
    sig = c.save(
        path(name), dict(name=name, cost=c.cost(start), bindings=bindings, **data)
    )
    print(name, sig, round(c.cost(start)["wall_s"], 2), flush=True)
