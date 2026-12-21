"""Evidence common to the single-backbone illustrated question study."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

A = c.BASE / "pictured-catalogue"
W = c.HOME / "pictured-catalogue"
R = Path("research/pictured_catalogue")
PLAN = "7e580e6cd80bc942446849935b4806d545381898ae6f9e74e1b5b27529b9f3e9"
PROOF = "53aa3525d2f02763a6288e8b0a168f9f23e94b0f81afc1e55bad547f9a36436e"
PAST = "b37f095775425d1ff2a67c7a2865d1d9917b19ba49a8086bdcf7e2a648f9a8c5"
SCORED = "df4c7ff8dbea73afe77aa97d75ad244bb1f60aacb159d4a203b9a04527eefa59"
SEED = 1200416
REQUESTS = W / "inputs"
OUTPUT = W / "production"
REFERENCE = REQUESTS / "references.jsonl.gz"
METHODS = ("greedy", "pooled", "crossed", "both")
VIEWS = ("clear", "blind")
PRESENTATIONS = [(lang, reverse) for lang in ("en", "zh") for reverse in (False, True)]


def path(name):
    return A / (name + ".json")


def begin(name, *, gpu=False):
    t = c.start()
    if (
        int(c.cost(t)["memory.max"]) > (20 if gpu else 8) << 30
        or not gpu
        and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    ):
        raise RuntimeError("Workstation bounds")
    if path(name).exists():
        raise FileExistsError(path(name))
    c.check(A / "protocol.md", PLAN)
    c.check(A / "proof.json", PROOF)
    return t


def publish(name, t, bindings, **info):
    if bindings.get(str(A / "protocol.md")) != PLAN:
        raise ValueError("Wrong plan")
    c.verify(bindings)
    pin = c.save(path(name), dict(name=name, bindings=bindings, cost=c.cost(t), **info))
    print(name, pin, round(c.cost(t)["wall_s"], 3), flush=True)


def read(name, expected):
    if not expected:
        raise ValueError("An external commitment is required")
    data = c.read(path(name), expected)
    if data["name"] != name or data["bindings"].get(str(A / "protocol.md")) != PLAN:
        raise ValueError("Expected this study")
    c.verify(data["bindings"])
    return data


def inputs(meta):
    rows = list(
        c.consume(REQUESTS / "sources.jsonl.gz", meta["files"]["sources.jsonl.gz"])
    )
    assert len(rows) == meta["total"] == len({r["id"] for r in rows})
    assert all(set(q) == {"id", "rgb", "png"} for q in rows)
    return rows, c.check(REQUESTS / "questions.zip", meta["files"]["questions.zip"])


def orientation(method):
    if method not in METHODS:
        raise ValueError("Unknown treatment")
    return (
        "pooled" if method in ("pooled", "both") else "greedy",
        "reverse" if method in ("crossed", "both") else "single",
    )
