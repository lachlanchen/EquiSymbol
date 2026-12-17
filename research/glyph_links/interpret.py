"""Interpret and grade the original reply pixels after complete collection."""

import os
import sys
from time import perf_counter

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read
from research.glyph_composition import grade as old
from research.drawing_order import interpret as previous_grades
from . import train as t, emit as e
from .sources import s, HOME, PUBLIC, CODE, DATA

HISTORY = "f7cb5fcebd3faaeb4df186ad1eb544928083039cb48673ea79487951b1fc58b4"

INDEX = PUBLIC / "readings.json"
TABLE = HOME / "readings.jsonl.gz"


def check(pin):
    release = e.verify(pin)
    previous = previous_grades.verify(HISTORY)
    assert (
        previous["bindings"]["freeze"]
        == "8089e143b6d59c85c2a99cc781b0ed815bf28c56ce3ab5e62ef6e464fd2b3856"
    )
    return dict(
        freeze=pin,
        replies=release["records"],
        previous=HISTORY,
        original=previous["ledger"],
        scoring=previous["bindings"],
        program=sha(CODE / "interpret.py"),
    )


def rows(spec):
    src = s.a.plan.Sources()
    palette = e.g.palette((s.d.DATA / "pixels.npy").read_bytes())
    assert sha(s.d.DATA / "pixels.npy") == read(s.d.NOTE)["files"]["pixels.npy"]
    pictures = old.interpretations(src, s.a.verify(s.INPUT))
    previous = old.previous_answers()
    expected = old.dictionary_labels()
    raw = load_rows(e.REPLIES, spec["replies"])
    archived = load_rows(previous_grades.TABLE, spec["original"])
    for changed, cases in ((True, s.requests(src, DATA)), (False, s.a.cases(src))):
        for i, req in enumerate(cases):
            r = next(raw)
            key = req.key()
            assert r["reworded"] == changed and r["query"] == key
            drafts = {name: e.g.recover(req, palette, y) for name, y in r["results"].items()}
            assert tuple(drafts) == t.ARMS
            if req.kind == "dictionary":
                details = old.reference_table(src.joint, req, drafts, expected, palette)
            else:
                replies = {name: resp.display(src.joint) for name, resp in drafts.items()}
                details = old.grade_images(req, replies, pictures, previous)
            record = dict(**key, **details, reworded=changed)
            prior = next(archived)
            assert {k: v for k, v in prior.items() if k != "grades"} == {
                k: v for k, v in record.items() if k != "grades"
            }
            assert not set(prior["grades"]).intersection(t.ARMS)
            assert "combined" in prior["grades"] and "rehearse" in prior["grades"]
            for arm in set(prior["grades"]).intersection(details["grades"]):
                assert prior["grades"][arm] == details["grades"][arm]
            record["grades"].update(prior["grades"])
            yield record
            if (i + 1) % 512 == 0:
                print("checked", changed, i + 1, flush=True)
        assert i + 1 == (1024 if changed else 5120)
    for it in (raw, archived, expected):
        assert next(it, None) is None


def verify(pin):
    q = s.check.read(INDEX, pin)
    assert q["bindings"] == check(q["bindings"]["freeze"])
    s.check.check(TABLE, q["ledger"])
    return q


def run(pin):
    root = s.bounds(8, False)
    start = perf_counter()
    if TABLE.exists() or INDEX.exists():
        raise FileExistsError(TABLE)
    links = check(pin)
    digest = save_rows(TABLE, rows(links))
    n = sum(1 for _ in load_rows(TABLE, digest))
    assert n == 6144
    write(INDEX, dict(bindings=links, ledger=digest, requests=n, cost=e.g.receipt_for_seal(root, start)))
    print("assessed", n, sha(INDEX), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run(*sys.argv[1:])
