"""Bind the frozen writer and separate the second reader from all assessments."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.printed_address import study as prior, fetch

A = Path("evidence/stream-v1/glyph-reentry")
R = Path("research/glyph_reentry")
W = Path.home() / ".cache/equisymbol/glyph-reentry"
M = c.M
D = Path("models/glyph-stream/glyph-reentry")
SEED = 1200439
SOURCE = "0a2c5e8e8fd3f4d9416cbc766356d499cb06906065943b0292944221a2f374f9"
EDITION = "7d9823d95fe6a19df3901c1dbaa32633598d40477e8586afdd468690d48b77cf"
ISSUED = "aacbf134ee9927aec3682346258abc47576f584c4141b0ab1e35d3d3fe589119"
PINS = {
    str(
        A / "protocol.md"
    ): "71c801d3c938e847d077c1a8335f6ef677208399b448566a66bdc51490feae47",
    str(
        A / "value.md"
    ): "e88cd04fee2cfc2f9ff3d6e57da75848c25e2940be95523fe7db6776519e08dc",
    str(
        A / "proof.json"
    ): "39e61172a0bd2986f6bb69b94665334262bdb48f3d2d5f9c306e68ec5333121d",
    str(prior.path("source")): SOURCE,
    str(fetch.RECEIPT): EDITION,
    str(prior.path("emit")): ISSUED,
}
ARMS = ("combined", "map", "reply", "transferred", "image")
VIEWS = ("intact", "exchanged")
PARTS = ("detector", "matcher")
STAGES = (
    "source",
    "preflight",
    *PARTS,
    "emit",
    "seal",
    "named",
    "result",
    "recount",
    "product",
)


def path(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    return A / (stage + ".json")


def weight(name):
    if name not in PARTS:
        raise ValueError(name)
    return D / (name + ".safetensors")


def begin(stage, gpu=False):
    t = c.start()
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 16) << 30:
        raise ValueError("Memory limit")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise ValueError("CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise PermissionError("Private storage required")
    return t


def bind(*paths):
    return (
        PINS
        | c.common()
        | c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                R / "source.py",
                M / "glyph_query.py",
                "research/formal/GlyphReentry.lean",
                "radial/stream_actions.py",
                "radial/stream_raster.py",
                prior.R / "__init__.py",
                prior.R / "fetch.py",
                prior.R / "study.py",
                prior.R / "source.py",
                M / "ink.py",
                M / "reading.py",
                *paths,
            ]
        )
    )


def publish(stage, start, b, **data):
    c.verify(b)
    p = path(stage)
    sha = c.save(p, dict(stage=stage, bindings=b, cost=c.cost(start), **data))
    p.chmod(0o644)
    print(stage, sha, round(c.cost(start)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("External SHA required")
    p = path(stage)
    r = c.read(p, pin)
    if r["stage"] != stage or not PINS.items() <= r["bindings"].items():
        raise ValueError("Invalid stage")
    c.verify(r["bindings"])
    return r, r["bindings"] | {str(p): pin}
