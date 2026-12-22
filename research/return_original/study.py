"""Second visual reading at original resolution. Fixed code and resource boundaries."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.conditional_ink import study as prior

A = c.BASE / "return-original"
R = Path("research/return_original")
W = Path.home() / ".cache/equisymbol/return-original"
D = Path("models/glyph-stream/return-original")
SEED = 1200468
PLAN = "f7eea28cad559ffacef1ab1c5bf8176c75ceb8d423c3f48136e870969ad6e40f"
METHOD = "b6ada9654c1c4b17511fd633731e1c29a8c64922ff3f45e2ad60220889515c72"
PROOF = "2f42032362baf3b67a276dd9b0d17ba27175fea913027c2396ea036805150da6"
THEORY = "42baa397164890f000ae868915361d1d69fba30e2f0b4ce639089ab97510c0bb"
FORMAL = "research/formal/ReturnOriginal.lean"
PINS = {
    str(
        A / "replay.md"
    ): "a37f6e392a90b95907854609debe05e3e395f4b7047e6539cc7693202a6f08b0",
    str(A / "protocol.md"): PLAN,
    str(A / "method.md"): METHOD,
    str(A / "proof.json"): PROOF,
    str(A / "theory.md"): THEORY,
    str(prior.A / "method.md"): prior.METHOD,
}
STAGES = (
    "material",
    "trial",
    "fit",
    "emit",
    "seal",
    "result",
    "recount",
    "service",
    "display",
)


def path(stage):
    if stage not in STAGES:
        raise ValueError("Unknown release")
    return A / (stage + ".json")


def begin(stage):
    t = c.start()
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise ValueError("Choose a private staging area")
    if path(stage).exists():
        raise FileExistsError("Release exists")
    gpu = stage in ("trial", "fit", "emit", "service")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU stage")
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30:
        raise MemoryError("Check cgroup")
    c.verify(PINS)
    proof = c.read(A / "proof.json", PROOF)
    assert proof["count"] == 23
    c.check(FORMAL, proof["modules"][FORMAL]["source"])
    return t


def bind(*more):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                c.M / "return_original.py",
                c.M / "glyph_query.py",
                c.M / "word_vision.py",
                c.M / "reading.py",
                c.M / "ink.py",
                FORMAL,
                *more,
            ]
        )
    )


def publish(stage, t, b, **kwargs):
    c.verify(b)
    co = c.cost(t)
    maximum = dict(trial=3600, fit=14400, emit=14400).get(stage, 7200)
    assert co["wall_s"] < maximum and not int(co["memory.swap.peak"])
    pin = c.save(path(stage), dict(stage=stage, cost=co, bindings=b, **kwargs))
    path(stage).chmod(0o644)
    print(stage, pin, round(co["wall_s"], 3), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("External release checksum required")
    doc = c.read(path(stage), pin)
    if doc["stage"] != stage or not PINS.items() <= doc["bindings"].items():
        raise ValueError("Unknown study")
    c.verify(doc["bindings"])
    return doc, doc["bindings"] | {str(path(stage)): pin}
