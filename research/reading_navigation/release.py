"""Rebuild all original, learned, and exchanged evidence without a reference join."""

import numpy as np
from research.reading_on import release as r
from . import collection as d, study as s
from .study import c, o
from . import passages as h

SOURCES = [s.R / "collection.py", s.R / "release.py", *h.SOURCES, *r.INTERNAL]
METHODS = (
    *("write_" + name for name in d.ALL),
    *("say_" + name for name in d.CASES),
    "transfer",
    "lead_control",
    "lead_predict",
)


def picked(row, selection, collection):
    return collection.choice(row, selection)


def quotation(row, selected, name):
    cut = selected[name]
    text = row["windows"][cut["window"]]
    assert 0 <= cut["start"] < cut["end"] <= len(text)
    answer = text[cut["start"] : cut["end"]]
    assert 1 <= len(answer) <= 48
    return answer


def summarize(raw, record):
    assert len(raw) == record["length"] * 128 and c.digest(raw) == record["display"]


def reconstruct(data, item, pick, issued, table, known):
    assert item["id"] == issued["id"] == pick["id"]
    selected = picked(item, pick, data)
    assert selected == issued["chosen"]
    assert set(issued["arms"]) == set(METHODS)
    question = data.ink(item["q"])
    pages = {k: data.ink(item["windows"][i]) for k, i in selected.items()}
    for arm in METHODS:
        record = issued["arms"][arm]
        if arm == "transfer":
            lo, hi = record["span"]
            assert 0 <= lo < hi <= len(item["original"]) and hi - lo <= 128
            assert record["stop"] == "interval" and np.isfinite(record["score"])
            raw = pages["original"][128 * lo : 128 * hi]
        elif arm.startswith("write_"):
            raw = r.verify_trace(
                "follow", record, r.address(pages[arm[6:]], question), table, known
            )
        elif arm.startswith("lead_"):
            raw = r.lead(pages[arm[5:]])
            assert (
                record["span"] == [0, len(raw) // 128] and record["stop"] == "boundary"
            )
        else:
            name = arm[4:]
            chosen = pick[name]
            raw = data.ink(quotation(item, pick, name))
            assert record["stop"] == "interval" and record["span"] == [
                chosen["start"],
                chosen["end"],
            ]
            assert record["window"] == chosen["window"]
        summarize(raw, record)
        yield arm, record, raw


def dataflow(write):
    measured = s.read("write", write)
    selection, data, picks = d.load_cases(measured["pickup"])
    assigned = list(s.records(measured, "calls.gz"))
    original = o.read("roster", s.ROSTER)
    table = h.array(original, "tiles")
    known = set(map(bytes, table))
    assert len(data.rows) == len(assigned) == measured["questions"]
    return measured, selection, data, picks, assigned, table, known
