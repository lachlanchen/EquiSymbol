"""Short prompts use the stock reader. Keys enter only in separate stages."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.reading_library import study as b

R = Path("research/long_documents")
A = c.BASE / "long-documents"
W = c.HOME / "long-documents"
S = b.S
P = W / "pdf"
PLAN = "db525df1137a7e48b7b30c1326d628a1c7686e1fc3275a49f4b17a63675dbef8"
MANIFEST = "eef6a42de7efc1c47a5b6b936fc36688a6655312aa5d750b66cd50b49c756649"
V2 = "ed771241fa1916659ded272997011e0496cf3ca86ed339bc6a1ace1447b51529"
V2_FILE = W / "samples.json"
SEED = 512119
METHODS = (
    "full",
    "bigram",
    "chain",
    "picture",
    "typed",
    "joint_picture",
    "joint_typed",
)
ALL = METHODS + ("given", "displaced")
INPUTS = "queries.gz"
LOCATIONS = "locations.gz"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *paths, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    return t, c.common() | c.pins(
        (
            R / "__init__.py",
            R / "study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(A / "publisher.json", MANIFEST),
            *paths,
        )
    )


def publish(stage, t, bind, **fields):
    c.verify(bind)
    print(
        stage,
        c.save(path(stage), dict(stage=stage, bindings=bind, cost=c.cost(t), **fields)),
        flush=True,
    )


def read(stage, pin):
    report = c.read(path(stage), pin)
    assert (
        report["stage"] == stage and report["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(report["bindings"])
    return report


def file(r, k):
    return c.check(W / k, r["files"][k])


def rows(r, k):
    return list(c.consume(W / k, r["files"][k]))


def document(entry):
    return c.check(P / (entry["name"] + ".pdf"), entry["sha"])


def roster(r):
    source = rows(r, INPUTS)
    assert sum(len(x["questions"]) for x in source) == r["requests"] and len(
        {x["name"] for x in source}
    ) == len(source)
    assert [x["group"] for x in source] == list(range(len(source)))
    return source
