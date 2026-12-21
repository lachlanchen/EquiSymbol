"""Shared evidence and bounded ownership of the visual subject comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "visible-subject"
W = c.HOME / "visible-subject"
R = Path("research/visible_subject")
MODEL = Path("models/glyph-stream/visible-subject")
PLAN = "27c1c7d52893256c130e183d621bbec3918e783084464610efdf178a61e6026b"
PROOF = "60a6375c4fa0b085a332f29eb819a3c1effd9ab1192c8fab7c86924da41d5975"
PRIOR = "2e90f72a31da776a6a2d00f40f33b117d484677b6bf8051f9e86ed9268b33e26"
SEED = 1200422
PROBES = ("closed", "open", "point", "previous", "joint")
FRAMES = W / "frames"
ARCHIVE = W / "production"
POST = W / "references"
N = 16384


def rank(tag):
    return c.digest(f"visible-subject/{SEED}/" + tag)


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if not gpu and (
        int(c.cost(start)["memory.max"]) > 8 << 30
        or os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    ):
        raise RuntimeError("Unexpected training resource")
    if path(name).exists():
        raise FileExistsError(path(name))
    c.check(A / "protocol.md", PLAN)
    c.check(path("proof"), PROOF)
    return start


def publish(stage, t, bindings, **data):
    assert (
        bindings[str(A / "protocol.md")] == PLAN
        and bindings[str(path("proof"))] == PROOF
    )
    c.verify(bindings)
    entry = dict(stage=stage, bindings=bindings, cost=c.cost(t), **data)
    pin = c.save(path(stage), entry)
    print(stage, pin, round(entry["cost"]["wall_s"], 2), flush=True)
    return pin


def load(stage, pin):
    if not pin:
        raise ValueError("Need external receipt SHA")
    item = c.read(path(stage), pin)
    if item["stage"] != stage or item["bindings"].get(str(A / "protocol.md")) != PLAN:
        raise ValueError("Unexpected receipt")
    c.verify(item["bindings"])
    bound = item["bindings"] | {str(path(stage)): pin}
    return item, bound


def inputs(data):
    rows = list(c.consume(FRAMES / "source.jsonl.gz", data["files"]["source.jsonl.gz"]))
    assert len(rows) == len({x["id"] for x in rows}) == data["pairs"] * 8
    assert all(
        set(x) == {"id", "rgb", "png"} and x["id"] == rank("photo/" + x["png"])
        for x in rows
    )
    return rows, c.check(FRAMES / "requests.zip", data["files"]["requests.zip"])
