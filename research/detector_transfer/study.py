"""Training subset disjointness, evidence provenance and resource accounting."""

from pathlib import Path
import os

from research.amount_reader import study as old
from research.visual_dialogue import common as c

R = Path("research/detector_transfer")
A = c.BASE / "detector-transfer"
D = Path("models/glyph-stream/detector-transfer")
W = Path.home() / ".cache/equisymbol/detector-transfer"
SEED = 1200438
FOLDS = 4
SOURCE = "68788ee35fc660a142306efe3482d99addb2014d60125770f52fa81bfe26dbf0"
DETECTOR = "7a94815d8983fa5a0e9d2622e9ad3e90647397623233915cab0c2e9fc34a692e"
GRADE = "f4e3a4503eeb23a08af695fa128127069214b71764f3d2230c0c612232095f72"
RECOUNT = "d7d63029b93780dc8e52e27d0ed1c269a8bfcecb35d4c271beecc3a313996b26"
PLAN = "526b3c02dd11b2893bce6867911c8158e441a2913350ece9f7e89aef2bc7dcc8"
PINS = {
    str(A / "protocol.md"): PLAN,
    str(
        A / "proof.json"
    ): "31df29b5d4c6a02aeab82ddf170dbf8cf10a58e83d93cc2dc2a146c1ff10eedb",
    str(
        A / "transfer.md"
    ): "a05e9584ffaf6a61c88937c379a2d960badbcbdfd2f7ea05e311762fa6095a7d",
    str(old.address("source")): SOURCE,
    str(old.address("fit-detector")): DETECTOR,
    str(old.address("grade")): GRADE,
    str(old.address("recount")): RECOUNT,
    str(
        old.address("diagnosis")
    ): "13d360757544581941ac3e9d08a97dd89416680240aabdcddc8e9df6f64361a9",
}

EXPOSURE = ("inside", "outside")
TEACHERS = tuple(f"omit{i}" for i in range(FOLDS))
PARTS = tuple(h + "-" + v for h in ("pen", "assign") for v in EXPOSURE)
STAGES = (
    "folds",
    *TEACHERS,
    "observations",
    *PARTS,
    "emit",
    "seal",
    "result",
    "recount",
    "demo",
)
CACHE = W / "banks"
PUBLIC_KEYS = ("outside", "inside", "new_assign", "new_pen")
METHODS = dict(
    outside=("outside", "outside"),
    inside=("inside", "inside"),
    new_assign=("outside", "inside"),
    new_pen=("inside", "outside"),
)


def path(name):
    if name not in STAGES:
        raise ValueError(name)
    return A / (name + ".json")


def weight(key):
    if key in TEACHERS:
        return W / (key + ".safetensors")
    if key not in PARTS:
        raise ValueError(key)
    return D / (key + ".safetensors")


def begin(stage, gpu=False):
    t = c.start()
    if not gpu and (
        int(c.cost(t)["memory.max"]) > 8 << 30 or os.environ.get("CUDA_VISIBLE_DEVICES")
    ):
        raise RuntimeError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise RuntimeError("Private experiment storage required")
    c.verify(PINS)
    return t


def bind(*paths):
    return PINS | c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            "research/formal/DetectorTransfer.lean",
            "research/visual_dialogue/common.py",
            old.R / "study.py",
            old.R / "fit.py",
            old.R / "teach.py",
            old.R / "strips.py",
            old.R / "amounts.py",
            c.M / "amount_lens.py",
            c.M / "occupancy.py",
            c.M / "receipts.py",
            c.M / "ink.py",
            "research/stream_runtime.py",
            "research/follow_ink/machine.py",
            *paths,
        ]
    )


def publish(stage, t, b, **fields):
    c.verify(b)
    f = path(stage)
    h = c.save(f, dict(stage=stage, bindings=b, cost=c.cost(t), **fields))
    f.chmod(0o644)
    print(stage, h, round(c.cost(t)["wall_s"], 3), flush=True)


def read(stage, pin):
    f = path(stage)
    if not pin:
        raise ValueError("Expected external digest")
    z = c.read(f, pin)
    if z["stage"] != stage or not PINS.items() <= z["bindings"].items():
        raise ValueError("Mismatched experiment")
    c.verify(z["bindings"])
    return z, z["bindings"] | {str(f): pin}


def signature(seq):
    return c.digest(c.orjson.dumps(seq, option=c.orjson.OPT_SORT_KEYS))
