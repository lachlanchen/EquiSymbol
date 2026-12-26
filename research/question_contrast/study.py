"""Integrity and limits. Keep all source and response wording private."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from .fetch import A, W as ORIGINALS, PLAN

# Keep the original archives in their authenticated cache. Write tensors,
# model states and replies to private space on the project volume.
W = c.HOME / "question-contrast"

R = Path("research/question_contrast")
M = c.M
METHOD = "78f72bc284e9ae6e2b8429905924479909a8e8175a2850aa1176753f32735df7"
PROOF = "0e7ac791f62d557bf113b6dfe5ab8832390c5c5a0258c70a04ae3b99caedf0ab"
INK_JOINS = "ed540b1dc170283173ccb7e93d19717d02badc39f91e2acc10aa9ffcc702bd85"
INK = "50a78febd052017cf887d1a77949440996110cee3c16d6a888d16a6ea828b54e"
FITS = ("answer", "index", "paint")
ARMS = ("ink", *FITS)
MODES = ("picture", "typed", "exchange")
KEYS = tuple(
    (k, v)
    for v, S in zip(MODES, (ARMS, ("ink", "paint"), ("paint",)), strict=True)
    for k in S
)
LANG = ("AR", "DE", "FR", "IT", "JA", "KR", "RU", "TH", "VI")
SEED = 1200469
HORIZON = 48
MAX_TRAIN = 4096
EXTRA = 64
ORDER = 8
FOLDER = W / "inputs"
WEIGHTS = W / "weights"


def path(name):
    return A / (name + ".json")


def begin(name, *, gpu=False):
    os.umask(0o077)
    t = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(t)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("Use a single bounded CPU for preparation and scoring")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    for folder in (ORIGINALS, W):
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or folder.stat().st_uid != os.getuid()
            or folder.stat().st_mode & 0o077
        ):
            raise PermissionError("Expected private data storage")
    c.check(A / "protocol.md", PLAN)
    c.check(A / "method.md", METHOD)
    for root, module, pin, count in [
        (A, "QuestionContrast", PROOF, 18),
        (A / "positioning", "InkJoins", INK_JOINS, 11),
    ]:
        proof = c.read(root / "proof.json", pin)
        src = "research/formal/" + module + ".lean"
        c.check(src, proof["modules"][src]["source"])
        if proof["modules"][src]["count"] != count:
            raise ValueError("Theory changed")
    return t


def bind(*files):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            A / "method.md",
            A / "proof.json",
            A / "positioning/proof.json",
            "research/formal/QuestionContrast.lean",
            "research/formal/InkJoins.lean",
            R / "__init__.py",
            R / "study.py",
            R / "fetch.py",
            M / "positioned.py",
            M / "contrast_input.py",
            M / "prompt.py",
            M / "question_contrast.py",
            M / "surface.py",
            M / "reading_gain.py",
            "equisymbol/visual_trace.py",
            "radial/stream_shaping.py",
            "radial/stream_actions.py",
            "radial/stream_visible_law.py",
            "radial/stream_tape.py",
            *files,
        ]
    )


def read(stage, pin):
    if not pin:
        raise ValueError("Specify an external receipt digest")
    result = c.read(path(stage), pin)
    if (
        result["stage"] != stage
        or result["bindings"][str(A / "protocol.md")] != PLAN
        or result["bindings"][str(A / "method.md")] != METHOD
    ):
        raise ValueError("Mismatched stage")
    c.verify(result["bindings"])
    return result


def publish(stage, t, bindings, **out):
    c.verify(bindings)
    cost = c.cost(t)
    digest = c.save(path(stage), dict(stage=stage, cost=cost, bindings=bindings, **out))
    print(stage, digest, round(cost["wall_s"], 3), flush=True)
