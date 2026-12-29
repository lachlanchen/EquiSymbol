"""Shared sealed addresses. Never redistribute the evaluation material."""

from __future__ import annotations

import os
from pathlib import Path

from research.visual_dialogue import common as c
from . import source

A = c.BASE / "observed-pages"
W = source.BASE
R = Path("research/observed_pages")
PLAN = "ef5494b344987e62b61111f7e0b8720df92020772392d37fd51610d772cbe416"
KINDS = (
    ("ZH_DocVQA", "cn", 64),
    ("Captured Doc", "en", 32),
    ("movie_poster", "en", 32),
    ("RICO", "en", 32),
)
METHODS = ("extract", "quote", "passage", "guided", "wide", "auto")
PICTURES = ("original", "displaced")
M = Path("equisymbol/document_eye")
QUESTIONS = "questions.jsonl.gz"
SEED = 30261231
VERSION = "observed/v1"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *bind):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert (
        not W.is_symlink()
        and W.is_dir()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    return t, c.pins(
        [
            R / "__init__.py",
            R / "source.py",
            R / "study.py",
            R / (stage + ".py"),
            c.check(A / "protocol.md", PLAN),
            Path("research/visual_dialogue/common.py"),
            *bind,
        ]
    )


def read(stage, pin):
    receipt = c.read(path(stage), pin)
    c.verify(receipt["bindings"])
    assert (
        receipt["stage"] == stage
        and receipt["bindings"][str(A / "protocol.md")] == PLAN
    )
    return receipt


def finish(stage, t, b, **data):
    c.verify(b)
    key = c.save(path(stage), dict(cost=c.cost(t), bindings=b, stage=stage, **data))
    read(stage, key)
    print(stage, key, flush=True)


def raw(path, blob):
    h = c.digest(blob)
    if path.exists():
        c.check(path, h)
    else:
        assert c.install(path, lambda f: f.write(blob)) == h
    return h


def img(key):
    assert len(key) == 64 and bytes.fromhex(key)
    return c.check(W / "png-jpg" / key, key).read_bytes()


def rank(source_id, digest):
    return c.digest(f"{VERSION}/{source_id}/{digest}")


def cases(receipt):
    cases = receipt["cases"]
    assert (
        len(cases)
        == len({x["picture"] for x in cases})
        == len({x["id"] for x in cases})
    )
    assert all(
        r["index"] == i and r["rank"] == rank(r["id"], r["source"])
        for i, r in enumerate(cases)
    )
    for name, lang, n in KINDS:
        group = [x for x in cases if x["dataset"] == name]
        assert 1 < len(group) <= n and group == sorted(
            group, key=lambda x: (x["rank"], x["row"])
        )
        for i, x in enumerate(group):
            assert (
                x["donor"] == group[(i + 1) % len(group)]["index"]
                and x["language"] == lang
            )
    return cases


def plan(cases):
    serial = 0
    for i, x in enumerate(cases):
        j = i % len(METHODS)
        for k, method in enumerate(METHODS[j:] + METHODS[:j]):
            for side in PICTURES[:: (-1 if (i + k) % 2 else 1)]:
                donor = cases[i if side == "original" else x["donor"]]
                yield dict(
                    serial=serial,
                    index=i,
                    id=x["id"],
                    dataset=x["dataset"],
                    question=x["question"],
                    mode=method,
                    side=side,
                    owner=donor["index"],
                    source=donor["source"],
                )
                serial += 1


def inputs(doc):
    rows = cases(doc)
    private = list(c.consume(W / QUESTIONS, doc["sealed"]))
    assert len(rows) == len(private)
    for x, q in zip(rows, private, strict=True):
        assert x["id"] == q["id"] and x["question"] == c.digest(q["question"])
        img(x["source"])
    return rows, [r["question"] for r in private]
