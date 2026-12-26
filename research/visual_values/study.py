"""Independent storage, fixed counts and stage-to-stage closure."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.reading_gain import study as gain
from equisymbol.visual_dialogue.visual_values import ROOT, ARMS

A = c.BASE / "visual-values"
R = Path("research/visual_values")
W = c.HOME / "visual-values"
M = c.M / "visual_values.py"
LEAN = Path("research/formal/VisualValues.lean")
PROTOCOL = "9105a0c5910543a21480fbfb07d727226118bf62ec33688523af5f36bd5c532b"
THEORY = "ec85d910aaf6369d2bb8343a7add81d5d8837c6310a44c02b12c8c0ecde2740b"
PROOF = "6f5b774206e72324de965fdcefc1d077634a89e408ece7c1a05c3578a1c52391"


def trained(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return ROOT / (arm + ".safetensors")


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(start)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("Expected a bounded CPU stage")
    if gpu and os.getenv("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Expected GPU 0")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Expected private storage")
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "theory.md", THEORY)
    proof = c.read(A / "proof.json", PROOF)["modules"][str(LEAN)]
    assert proof["count"] == 17
    c.check(LEAN, proof["source"])
    return start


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
            gain.M,
            gain.R / "optimise.py",
            old.R / "learner.py",
            old.R / "bank.py",
            c.R / "learn.py",
            "research/reading_field/study.py",
            *more,
        ]
    )


def read(name, digest):
    if not digest:
        raise ValueError("Missing digest")
    report = c.read(path(name), digest)
    if (
        report["stage"] != name
        or report["bindings"][str(A / "protocol.md")] != PROTOCOL
    ):
        raise ValueError("Prior stage mismatch")
    c.verify(report["bindings"])
    return report


def publish(name, start, bindings, **out):
    c.verify(bindings)
    digest = c.save(
        path(name), dict(stage=name, bindings=bindings, cost=c.cost(start), **out)
    )
    print(name, digest, round(c.cost(start)["wall_s"], 2), flush=True)
