"""Original CPU evidence and data access for the registered fixed-site reading test."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.writing_hands import study as hx

NAME = "reading-chain"
R = Path("research/reading_chain")
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "8c9a00ff5a3bf010d70f6f7a52490461714f5e2e11cf832c69b2fe4e078bb467"
ANCHOR = "8a8c40214d257725e45628b14b08f2519e5004287fc177d133edfcf5ea294cf6"
LEAN = "039a763babef723477a1609d6810827f8695f74ffed2cc7531fe4dbd913e86ec"
SEED = 30270130
ARMS = ("local", "forward", "backward")


def anchor():
    fixed = hx.read("attribution", ANCHOR)
    cpu = hx.read("delivery", fixed["delivery"])
    check = hx.read("check", cpu["check"])
    result = hx.read("result", check["result"])
    seal = hx.read("seal", result["seal"])
    read = hx.read("read", seal["read"])
    restore = hx.read("restore", read["training"])
    hands = hx.read("hands", restore["training"]["hands"])
    assert check["verified"] and seal["verified"] and hands["steps"] == 32768
    assert hands["files"]["hands.safetensors"] == cpu["optics"]["network"]
    assert hands["grid"] == cpu["optics"]["grid"]
    return cpu, result["seal"], read


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 11 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    files = [
        R / "__init__.py",
        R / "study.py",
        "research/visual_dialogue/common.py",
        c.check(A / "protocol.md", PLAN),
        c.check(A / "kernel.json", LEAN),
        "research/formal/ReadingChain.lean",
        "tests/test_reading_chain.py",
        "equisymbol/reading_chain.py",
        "equisymbol/chain_camera.py",
        "research/writing_hands/study.py",
        c.check(hx.path("attribution"), ANCHOR),
        *[
            hx.path(k)
            for k in ("delivery", "check", "result", "seal", "read", "restore", "hands")
        ],
        *more,
    ]
    return t, c.pins(list(dict.fromkeys(map(str, files))))


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **values))
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
