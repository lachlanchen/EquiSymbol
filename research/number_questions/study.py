"""Single-owner experiment on the released DROP question variants."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.paragraph_arithmetic import study as prev

R = Path("research/number_questions")
E = Path("equisymbol")
NAME = "number-questions"
W = c.HOME / NAME
A = c.BASE / NAME
SOURCE = "ea1cfd038e38f8f300675b3680fe7d33793343afd2044b15e80449c80e84049e"
PLAN = "d507d5708a51aa7a506602a372179ad1458a6130903a8704662ad8525468c04b"
DECISION = "6f95ec3c8b6e0c3eed480291959bd20b2c744770943a51f7c2e1a5141b237234"
STATE = "7891146356eed24b449c52ec692d204d249d626387f48f143b9f713399fa6589"
TYPES = ("typed", "pictured")
RULES = ("ordinary", "single", "masked")
SEED = 30270182


def path(k):
    return A / (k + ".json")


def start(k, *deps):
    t = c.start()
    assert __debug__ and int(c.cost(t)["memory.max"]) <= 10 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "") and not path(k).exists()
    assert (
        W.is_dir()
        and W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    os.umask(0o077)
    decision = c.read(prev.path("verification"), DECISION)
    assert (
        decision["verified"]
        and decision["calculator"]
        and decision["selected"] == "places"
    )
    return t, c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            prev.R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            prev.path("verification"),
            c.check(W / "data.json", SOURCE),
            *deps,
        ]
    )


def signed(k, pin):
    row = c.read(path(k), pin)
    assert row["stage"] == k and row["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(row["bindings"])
    return row


def finish(k, t, b, **fields):
    c.verify(b)
    size = sum(f.stat().st_size for f in W.iterdir() if f.is_file())
    cost = c.cost(t)
    assert size < 3 << 30 and cost["memory.swap.peak"] == "0"
    pin = c.save(
        path(k), dict(stage=k, cost=cost, bytes_local=size, bindings=b, **fields)
    )
    signed(k, pin)
    print(k, pin, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    import gzip
    import json

    with gzip.open(file(doc, k)) as f:
        yield from map(json.loads, f)


def raw():
    return c.read(W / "data.json", SOURCE)


def qid(x):
    return x["query_id"].split("_")[0]
