"""Training on published annotations. Separate releases are required before scoring."""

from pathlib import Path
import os
from research.bilingual_evidence import study as earlier
from research.visual_dialogue import common as c

A = c.BASE / "conditional-ink"
W = Path.home() / ".cache/equisymbol/conditional-ink"
R = Path("research/conditional_ink")
D = Path("models/glyph-stream/conditional-ink")
SEED = 1200457
PLAN = "86b2e47be06a21d3402cd8c2d879f1aa04a846e5c031a99a12ea5002b23af491"
METHOD = "53909671ca5449573b0429311ca2e25a1cbf76e99701276370770b123ce2b606"
PROOF = "20e9ef2952ff5cb161af0be2cd39b32b72ada1cfcc011808ebf128fcf8c94781"
THEORY = "6c17e48d71b0c03ea201b09b06c29ff2328c4ccf5e2cfb6b9734968e04729dca"
DETECTOR = "b06bd3dcffe1144c59a7419be4f7a34aa262b9fdc2de93fcb5145e94ec50a1fc"
MATCHER = "aefa60513586ec62e4c5eaf7b1b39577007ea5c40b96ac4be9c86ec664e22561"
PINS = {
    str(A / "protocol.md"): PLAN,
    str(A / "theory.md"): THEORY,
    str(A / "method.md"): METHOD,
    str(A / "proof.json"): PROOF,
    str(earlier.A / "protocol.md"): earlier.PLAN,
}
STAGES = ("material", "trial", "fit", "emit", "seal", "result", "recount", "service")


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
    gpu = stage in ("trial", "fit", "emit")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU stage")
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30:
        raise MemoryError("Check cgroup")
    c.verify(PINS)
    return t


def bind(*more):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                c.M / "conditional_ink.py",
                c.M / "glyph_query.py",
                c.M / "word_vision.py",
                c.M / "reading.py",
                c.M / "ink.py",
                "research/formal/ConditionalInk.lean",
                *more,
            ]
        )
    )


def publish(stage, t, b, **kwargs):
    c.verify(b)
    co = c.cost(t)
    maximum = dict(trial=1800, fit=14400, emit=14400).get(stage, 7200)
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
