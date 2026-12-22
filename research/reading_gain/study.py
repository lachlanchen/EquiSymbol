"""Integrity and resource accounting shared by the channel gain study."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from equisymbol.visual_dialogue.reading_gain import FILE

A = c.BASE / "reading-gain"
R = Path("research/reading_gain")
M = c.M / "reading_gain.py"
LEDGER = A / "fit.jsonl.gz"
W = Path.home() / ".cache/equisymbol/reading-gain"
PRIVATE = W / "coordinates.safetensors"
PROTOCOL = "f8ab7a8700979e1ea1d46dbe9ae1ca050865da1ef107d5fe0fda4a331d57c99c"
PROOF = "3f1d15417ae7c19fefbcf30c4dbc22d4e043b117ec8d16bc34682f5219dec54c"
THEORY = "0b99e4243dabb1f2e266675f82bc51fa5aeb610d96b5fdb3b11cb8f8d7dc4387"
LEAN = Path("research/formal/ReadingGain.lean")


FITS = ("gain",)


def trained(arm="gain"):
    if arm not in FITS:
        raise ValueError(arm)
    return FILE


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
    assert proof["count"] == 23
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
