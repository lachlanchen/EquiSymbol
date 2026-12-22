"""The archived word writer and the paired-key comparison share immutable inputs."""

from __future__ import annotations
import os
from pathlib import Path

from research.writing_phrases import study as previous
from research.writing_phrases.study import c

R = Path("research/paired_letters")
A = Path("evidence/stream-v1/paired-letters")
W = Path.home() / ".cache/equisymbol/paired-letters"
MODEL = W / "writer.safetensors"
INVENTORY = "6c4ecb73e0eaf08447862474eea7819adc1a1483b0462e56219e5c5b460ae8fb"
BEFORE = "b8c348cdb3e0398b048ce5411c061bd2177a0596c006261031998bb372400a5b"
REHEARSAL = "91f2b03865a760a3ec53ba9f8f4f7e8d52c0acb47a4df3ceb7c5d31b3c3742cb"
FORMER_FREE = "db0e9545511e28caf7f333da75f3ccbd12ea6969691c296ad03f00c0eeda46de"
FORMER_FREE_SEAL = "e18e4be5740a35c8da0129a411b8fb47b44a1868168ad0456d94c6fc26bcc850"
FORMER_CHOICES = "10d113ae8616ee06192545b740c08c54c0aa5a6ac12ca0714a46c8fdbeb6e33c"
FORMER_SEAL = "a0f8ff146c804857ff1edd34b694353eb0ad2ecf07ed18762a7c1e500ae37eb0"
FORMER = "8152183d07e1408cf674aec25288d114079c423d253806f8e4419da025ce52b0"
FORMER_REPLAY = "c0ffbb203d2a1afb73a021e099f796f28e68b6c1f89ed95ee5c04f646341f3d9"
FORMER_CLI = "d4bd215b1552ba166633283ccb39feef86872ad02e4cbcb3343d71df8bdf17ef"
PLAN = "a5a30e0b866c9f32ad2e519659af49a56b4fcb865830f543dd084269dc1973da"
PROOF = "92f9741af00af7dd23350d470a1b43d78ef195dddd149c0357be67ab05382f78"
LEAN = "research/formal/PairedLetters.lean"
PIN = {str(A / "protocol.md"): PLAN, str(A / "proof.json"): PROOF}
FACES = previous.FACES
SPLITS = previous.SPLITS
STAGES = (
    "trial",
    "fit",
    "free",
    "frozen",
    "choices",
    "seal",
    "result",
    "recount",
    "service",
    "portable",
)


def path(tag):
    if tag not in STAGES:
        raise ValueError(tag)
    return A / (tag + ".json")


def begin(tag, gpu=False):
    t = c.start()
    if not __debug__ or os.getenv("CUDA_VISIBLE_DEVICES", "") != ("0" if gpu else ""):
        raise RuntimeError("Require one assigned owner")
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Check limits")
    if path(tag).exists():
        raise FileExistsError(path(tag))
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise RuntimeError("Private storage")
    c.verify(PIN)
    return t


def bind(*files):
    proof = c.read(A / "proof.json", PROOF)
    if proof["count"] != 16:
        raise ValueError("Wrong theorem set")
    c.check(LEAN, proof["modules"][LEAN]["source"])
    return PIN | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            LEAN,
            previous.M / "paired_letters.py",
            previous.M / "phrase_writer.py",
            previous.M / "gap_reader.py",
            *files,
        ]
    )


def sources():
    meta, b = previous.material(INVENTORY)
    fit, pre = previous.load("fit", BEFORE)
    if fit["material"] != INVENTORY or fit["trial"] != REHEARSAL or fit["discarded"]:
        raise ValueError("Need original training")
    if meta["phrases"] != 3847 or any(
        v["letter_aliases"] or v["row_aliases"] for v in meta["letters"]
    ):
        raise ValueError("Require distinct physical terms and corresponding rows")
    if meta["screen"]["retained"] != 553696:
        raise ValueError("Population mismatch")
    return fit, meta, b | pre | bind()


def read(tag, key):
    if not key:
        raise ValueError("Supply external pin")
    data = c.read(path(tag), key)
    if data["stage"] != tag or not bind().items() <= data["bindings"].items():
        raise ValueError("Unexpected study")
    c.verify(data["bindings"])
    return data, data["bindings"] | {str(path(tag)): key}


def save(tag, t, b, **values):
    cost = c.cost(t)
    if int(cost["memory.swap.peak"]) or cost["wall_s"] > (
        14400 if tag == "fit" else 7200
    ):
        raise RuntimeError(cost)
    c.verify(b)
    sha = c.save(path(tag), dict(stage=tag, bindings=b, cost=cost, **values))
    path(tag).chmod(0o644)
    print(tag, sha, round(cost["wall_s"], 2), flush=True)
