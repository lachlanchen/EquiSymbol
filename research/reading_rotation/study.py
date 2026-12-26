"""Independent storage, fixed counts and stage-to-stage closure."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.reading_gain import study as gain
from equisymbol.visual_dialogue.reading_rotation import ROOT, ARMS

A = c.BASE / "reading-rotation"
R = Path("research/reading_rotation")
W = c.HOME / "reading-rotation"
M = c.M / "reading_rotation.py"
LEAN = Path("research/formal/ReadingRotation.lean")
PROTOCOL = "30cb28f8d342414d599fcb6cf8cf882c8c5fff332ab2f53299c89420a2e6f179"
THEORY = "ef003656f03d6ce242999eb2732d962b879e82d2ec8049e211eb410242b25737"
PROOF = "2744950a9628538f7ed8eed70b1ca0165da12ceec7bf89fe589b01ba30a0b258"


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
    assert proof["count"] == 18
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
