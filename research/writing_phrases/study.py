"""Records bind source and optical evidence before either held answer join."""

import os
from .source import A, W, D, EDITION, PLAN, c
from research.idiom_paths import study as old

M = c.M
FOLDER = W / "training"
V = 8192
SPLITS = old.SPLITS
FACES = ("sans", "serif")
SEED = 1200445
METHOD = "64b11107750f812b453ca92c5ad98283ac8b657ff9cc1224c2eacb9c41b30106"
PROOF = "670cd895b44c2183bad4b46bc2f29cfb87016f9d0ec692f6639f3768f23aa328"
PINS = {
    str(A / "protocol.md"): PLAN,
    str(A / "edition.json"): EDITION,
    str(A / "method.md"): METHOD,
    str(A / "proof.json"): PROOF,
}
PROCESSES = (
    "material",
    "trial",
    "fit",
    "free",
    "frozen",
    "choices",
    "seal",
    "result",
    "recount",
    "service",
)


def path(tag):
    if tag not in PROCESSES:
        raise ValueError(tag)
    return A / (tag + ".json")


def begin(tag, gpu=False):
    t = c.start()
    if not __debug__ or bool(os.getenv("CUDA_VISIBLE_DEVICES")) != gpu:
        raise ValueError("Require the assigned device")
    if not gpu and int(c.cost(t)["memory.max"]) > 12 << 30:
        raise ValueError("CPU memory")
    os.umask(0o077)
    if not W.exists() or W.stat().st_mode & 0o077 or path(tag).exists():
        raise RuntimeError("Check prior state")
    c.verify(PINS)
    return t


def bind(*parts):
    return PINS | c.pins(
        [
            D / "__init__.py",
            D / "source.py",
            D / "study.py",
            "research/formal/OpenPhrase.lean",
            "research/visual_dialogue/common.py",
            "research/idiom_paths/source.py",
            "research/idiom_paths/study.py",
            "research/idiom_paths/material.py",
            *parts,
        ]
    )


def finish(tag, t, b, **values):
    cost = c.cost(t)
    if cost["wall_s"] > (14400 if tag == "fit" else 7200) or int(
        cost["memory.swap.peak"]
    ):
        raise RuntimeError("Exceeded budget")
    b |= bind()
    c.verify(b)
    digest = c.save(path(tag), dict(stage=tag, bindings=b, cost=cost, **values))
    path(tag).chmod(0o644)
    print(tag, digest, round(cost["wall_s"], 2), flush=True)


def load(tag, pin):
    if not pin:
        raise ValueError("External release hash required")
    record = c.read(path(tag), pin)
    if record["stage"] != tag or not bind().items() <= record["bindings"].items():
        raise ValueError("Different method")
    c.verify(record["bindings"])
    return record, record["bindings"] | {str(path(tag)): pin}


def material(pin):
    result, b = load("material", pin)
    for name, address in result["files"].items():
        c.check(FOLDER / name, address)
    return result, b
