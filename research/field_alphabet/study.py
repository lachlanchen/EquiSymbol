"""Receipts for the paired resolution comparison. No source quotes in public records."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.page_alphabet import study as earlier
from equisymbol.visual_dialogue import field_alphabet as m

A = c.BASE / "field-alphabet"
W = c.HOME / "field-alphabet"
R = Path("research/field_alphabet")
M = c.M / "field_alphabet.py"
PLAN = "27c044e780a37831829e78c0c88195c979e7a958e1e346e713fa0be4fc03b69c"
PROOF = "8a66850fb03d2b83ab97cf68f16b311acd0dc19f4382a5a0ca8c7f77ee854af5"
THEORY = "20d9cd0eb82ecd52a2fe08e3970306378eeee38d877f26479664985ac4478256"
PREFIX = "656cf96e7aa73e927c5a7245eb665284fe30a11770a2db58403e1c24f6438ba5"
PARENT = "2e12a4f6a322b6e1180960d6c0a07bd8292944a17a748b8a8bc7cebe4f5ddb0e"
CONTROL = "f2c0d6f3664bdb243039bd07d7a29a4c84d14cfd3cd9acbb037f673d9e15f8ab"
CLOSED = "596beabb9258c15ff2dcb542726272a02f5acb058eb4a4e9863c1c8deaef45ae"
FIT = W / "train.jsonl.gz"
WRITTEN = W / "answers"
F = Path("research/formal/FieldAlphabet.lean")
FULL = earlier.R
REQUESTS = earlier.REQUESTS
PLANES = earlier.PLANES
CACHE = earlier.CACHE
DRAWS = 10000
SEED = 1261229


def path(stage):
    return A / (stage + ".json")


def weights(mode):
    if mode not in m.MODES:
        raise ValueError(mode)
    return W / (mode + ".safetensors")


def begin(stage, gpu=False):
    t = c.start()
    if (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in (("0",) if gpu else ("", "-1"))
        or int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30
    ):
        raise RuntimeError("Unexpected device or memory budget")
    proof = c.read(path("proof"), PROOF)["modules"][str(F)]
    assert proof["count"] == 10
    c.check(F, proof["source"])
    c.check(A / "protocol.md", PLAN)
    c.check(A / "theory.md", THEORY)
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077 or W.stat().st_uid != os.getuid():
        raise PermissionError(W)
    return t


def bind(*extra):
    return earlier.bind(
        M,
        F,
        R / "__init__.py",
        R / "study.py",
        A / "protocol.md",
        A / "theory.md",
        path("proof"),
        FULL / "study.py",
        FULL / "project.py",
        FULL / "prefix.py",
        FULL / "learn.py",
        earlier.M,
        c.M / "reading.py",
        c.M / "ink.py",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        *extra,
    )


def read(stage, pin):
    if not pin:
        raise ValueError("External digest required")
    receipt = c.read(path(stage), pin)
    assert (
        receipt["stage"] == stage
        and receipt["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(receipt["bindings"])
    return receipt


def publish(stage, start, bound, **kw):
    c.verify(bound)
    pin = c.save(
        path(stage), dict(stage=stage, bindings=bound, cost=c.cost(start), **kw)
    )
    print(stage, pin, round(c.cost(start)["wall_s"], 3), flush=True)
