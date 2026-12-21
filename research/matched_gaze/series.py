"""Shared input closure and resource accounting for within-image reassignment."""

import os
from pathlib import Path

from research.optimal_view import audit as prior, bench
from research.reading_field import study as d
from research.reading_field.study import c
from . import rotation

HERE = Path("research/matched_gaze")
OUT = c.BASE / "matched-gaze"
PRIVATE = d.STORE / "matched-gaze"
FILES = ("emissions.jsonl.gz", "marks.zip")
MODES = ("field", "variable")


def path(stage):
    if stage not in ("emit", "verified", "result", "recount"):
        raise ValueError(stage)
    return OUT / (stage + ".json")


def begin(stage):
    clock = c.start()
    cap = 20 if stage == "emit" else 8
    if int(c.cost(clock)["memory.max"]) > cap << 30:
        raise RuntimeError("Process host memory cap")
    if cap == 8 and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("CPU work requested")
    if path(stage).exists():
        raise FileExistsError(path(stage))
    return clock


def bind():
    return bench.binding() | c.pins(
        [
            *(HERE / (s + ".py") for s in ("__init__", "rotation", "series", "emit")),
            *(OUT / k for k in ("protocol.md", "interaction.md", "proof.json")),
            "research/formal/MatchedGaze.lean",
            "research/optimal_view/audit.py",
            "research/visual_dialogue/responses.py",
            "tests/test_matched_gaze.py",
            "tests/test_matched_gaze_emit.py",
            "evidence/stream-v1/optimal-view/verified.json",
            d.E / "verified-8b.json",
            d.E / "verified-2b.json",
        ]
    )


def publish(stage, clock, pins, row):
    c.verify(pins)
    obj = dict(stage=stage, cost=c.cost(clock), bindings=pins, **row)
    print(stage, c.save(path(stage), obj), round(obj["cost"]["wall_s"], 2), flush=True)


def read(stage, pin):
    doc = c.read(path(stage), pin)
    if doc["stage"] != stage or not bind().items() <= doc["bindings"].items():
        raise ValueError("Different program or protocol")
    c.verify(doc["bindings"])
    return doc


def original(verified):
    """Use only the four fixed input fields, regions and released generation records."""
    link = bench.check("verified", verified)
    receipt, inputs, first, second = prior.closed(link["emit"], link["small"])
    n = d.TEST_COUNT
    assert link["data"] == receipt["data"] and link["original"] == receipt["original"]
    assert (
        n
        == link["observations_equal"]
        == link["questions"]
        == len(inputs)
        == len(second)
    )
    out = []
    for x, a, b in zip(inputs, first["8b"], second, strict=True):
        assert x["index"] == a["index"] == b["index"] == len(out)
        assert a["id"] == b["id"] == x["id"] and a["rgb"] == b["rgb"] == x["rgb"]
        assert a["question"] == b["question"] == c.digest(x["question"])
        bench.check_fixed(a, b["arms"]["variable"]["region"])
        out.append(dict(field=a["arms"]["field"], variable=b["arms"]["variable"]))
    pages = [r["rgb"] for r in inputs]
    sigma = rotation.donors(pages)
    counts = rotation.check(pages, sigma)
    assert len(counts) == 500 and len(inputs) == 2801
    return link, inputs, out, sigma


def lineage(doc):
    if set(doc["files"]) != set(FILES):
        raise ValueError("Missing answer archive")
    c.check(PRIVATE / FILES[1], doc["files"][FILES[1]])
    done = list(c.consume(PRIVATE / FILES[0], doc["files"][FILES[0]]))
    link, inputs, originals, sigma = original(doc["verified"])
    assert len(done) == len(inputs) and doc["data"] == link["data"]
    return inputs, originals, sigma, done
