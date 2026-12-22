"""Authenticated inputs and independent stops for one contextual word reader."""

from pathlib import Path
import os
from equisymbol.visual_dialogue import surround_reading as model
from research.word_binding import study as base
from research.visual_dialogue import common as c

A = c.BASE / "surround-reading"
R = Path("research/surround_reading")
W = Path.home() / ".cache/equisymbol/surround-reading"
D = Path("models/glyph-stream/surround-reading")
SEEDS = (1200454, 1200455, 1200456)
STAGES = ("observe", "fit", "emit", "seal", "result", "recount", "product")
VIEWS = ("rotated", "exchanged", "erased")
ALL = model.ARMS + VIEWS
PROTOCOL = "62ea6326be9a543053344a0504bcce43916787f28798669c1131b4c736ff249f"
METHOD = "d51985237684b2ccd3134eaa641d270ad29ec67f1be89e55295f46f1feb608e0"
PROOF = "e2f76ac942be84dfb8244308ba8e5d59fcdf801a0c293c833918876e37a83e1c"
THEORY = "e699dbb66624583699407ae7748d63cf306c23b6276a7d2e5344e0d07f80d294"
OBSERVED = "2ed3d26b5e40b1c5bf04f860cf799b78381372a5379125d1cf57a038a04efcd4"
SCORED = "5185b7b6cb0df12129ee392b49bc51c110b0aca2e1435525b380038ac6e84926"
PINS = {
    str(A / "protocol.md"): PROTOCOL,
    str(A / "method.md"): METHOD,
    str(A / "theory.md"): THEORY,
    str(A / "proof.json"): PROOF,
    str(base.path("observe")): OBSERVED,
    str(base.path("recount")): SCORED,
}


def path(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    return A / (stage + ".json")


def selector(seed, arm):
    if seed not in SEEDS or arm not in model.ARMS:
        raise ValueError("Check condition")
    name = f"{arm}-{seed}.safetensors"
    return (D if (arm, seed) == ("separation", SEEDS[0]) else W / "controls") / name


def visual(arm):
    if arm not in model.ARMS[1:]:
        raise ValueError(arm)
    return W / (arm + ".npy")


def start(stage, gpu):
    t = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(t)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("CPU-only stage")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    lean = Path("research/formal/SurroundReading.lean")
    entry = c.read(A / "proof.json", PROOF)["modules"][str(lean)]
    assert entry["count"] == 15
    c.check(lean, entry["source"])
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private destination required")
    return t


def bind(*files):
    return (
        base.bind(
            "research/formal/SurroundReading.lean",
            R / "__init__.py",
            R / "study.py",
            c.M / "surround_reading.py",
            base.R / "source.py",
            base.R / "observe.py",
            base.R / "fit.py",
            *files,
        )
        | PINS
    )


def publish(stage, t, b, **fields):
    c.verify(b)
    cost = c.cost(t)
    limit = 7200 if stage in ("observe", "fit", "emit") else 3600
    assert (
        cost["wall_s"] < limit
        and not int(cost["memory.swap.peak"])
        and PINS.items() <= b.items()
    )
    key = c.save(path(stage), dict(stage=stage, cost=cost, bindings=b, **fields))
    path(stage).chmod(0o644)
    print(stage, key, round(cost["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Supply an external digest")
    rec = c.read(path(stage), pin)
    if rec["stage"] != stage or not PINS.items() <= rec["bindings"].items():
        raise ValueError("Wrong stage")
    c.verify(rec["bindings"])
    return rec, rec["bindings"] | {str(path(stage)): pin}
