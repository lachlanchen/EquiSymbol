"""One question throughout, with no reference input or prompt annotation."""

from __future__ import annotations

from research.carried_answer import population as data
from research.carried_answer import study as carry
from research.carried_answer.emit import (
    ACTIONS as ACTIONS,
    inputs,
    chained,
)
import sys
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch

from equisymbol import responsive_page as live
from research.answer_bridge import emit as link
from research.crossed_lessons import study as cx, emit as previous
from . import study as s
from .study import c


def manifest(arm, ref):
    index = deepcopy(c.read(s.PARENT, s.PIN))
    old = index["parts"]["state"]
    weights = s.file(ref, arm + ".safetensors")
    assert (
        c.check(old, index["files"][old]["sha256"]).stat().st_size
        == weights.stat().st_size
    )
    del index["files"][old]
    index["parts"]["state"] = str(weights)
    index["files"][str(weights)] = dict(
        bytes=weights.stat().st_size, sha256=c.sha(weights)
    )
    index["fit"] = c.sha(s.path(arm))
    return index


def sources(doc):
    assert doc["verified"] and doc["original"] == s.PREVIOUS_DATA
    if doc["development"]["pairs"]:
        rows = list(s.rows(doc, data.DEV))
        assert (
            len(rows) == doc["development"]["count"] == 2 * doc["development"]["pairs"]
        )
        assert c.digest("".join(r["id"] for r in rows)) == doc["development"]["ids"]
        yield "fresh", rows, s.file(doc, data.MEDIA)
    yield from previous.sources(cx.read("population", s.PREVIOUS_DATA))


def named(actions):
    # Legacy acquisition helpers use "incoming" for the common camera owner.
    return {
        op: {"ordinary": arms["incoming"], "ends": arms["ends"]}
        for op, arms in actions.items()
    }


def generate(pop, eyes, bank):
    camera = eyes["incoming"]
    opened = lru_cache(4)(camera.open)
    start = perf_counter()
    for name, rows, archive in sources(pop):
        inputs(rows)
        with ZipFile(archive) as pages:
            for mode in link.VIEWS[:1]:
                for i in range(0, len(rows), 2):
                    if not i % 16:
                        print(
                            name, mode, i, round(perf_counter() - start, 3), flush=True
                        )
                    group = rows[i : i + 2]

                    def fetch(r, k):
                        return link.payload(r, pages, k, mode)

                    dest = fetch(group[0], "second")
                    assert dest == fetch(group[1], "second")
                    first = [
                        link.turn(
                            eyes,
                            None,
                            fetch(r, "first"),
                            fetch(r, "whole"),
                            bank,
                            opened,
                        )
                        for r in group
                    ]
                    for j, r in enumerate(group):
                        question = fetch(r, "whole")
                        initial, raw = first[j]
                        try:
                            view, _ = camera.question(question)
                        except ValueError:
                            view = None
                            seen = None
                        else:
                            seen = bank.images.add(link.join.packet(view))
                            assert all(
                                val.get("prompt", seen) == seen
                                for val in initial.values()
                            )
                        actions = dict(
                            first=initial,
                            via=chained(eyes, view, dest, raw, bank, opened),
                            exchanged=chained(
                                eyes, view, dest, first[j ^ 1][1], bank, opened
                            ),
                            bare=link.turn(eyes, None, dest, question, bank, opened)[0],
                            direct=link.turn(
                                eyes, None, fetch(r, "together"), question, bank, opened
                            )[0],
                        )
                        yield dict(
                            cohort=name,
                            i=i + j,
                            id=r["id"],
                            view=mode,
                            question=seen,
                            rows=named(actions),
                        )
                    bank.raw.clear()
                opened.cache_clear()


@torch.inference_mode()
def main(ends):
    tick, b = s.begin(
        "read",
        *link.dependencies(),
        *data.dependencies(),
        link.s.R / "emit.py",
        carry.R / "emit.py",
        carry.R / "study.py",
        carry.path("population"),
        s.R / "population.py",
        s.R / "emit.py",
        s.E / "carried_question.py",
        "tests/test_carried_question.py",
        *[s.path(v) for v in ("population", *s.FITS, "preflight")],
        cx.R / "emit.py",
        cx.path("read"),
        cx.path("ordinary"),
        c.check(cx.path("check"), s.CHECK),
        cx.path("population"),
    )
    check = cx.read("check", s.CHECK)
    score = cx.read("result", check["result"])
    old = cx.read("read", cx.read("freeze", score["freeze"])["read"])
    weights = cx.read("ordinary", s.ORDINARY)
    second = s.read("ends", ends)
    assert old["weight"]["ordinary"] == s.ORDINARY
    for k in ("course", "initial", "parent", "parameters", "visits", "plan"):
        assert weights[k] == second[k], k
    assert weights["terminal"] != second["terminal"]
    panel = s.read("population", second["population"])
    base = live.Reader.load(
        cx.file(old, "ordinary.json"), pin=old["files"]["ordinary.json"]
    )
    saved = s.W / "ends.json"
    index = manifest("ends", second)
    if saved.exists():
        assert c.read(saved) == index
    else:
        c.save(saved, index)
    files = {saved.name: c.sha(saved)}
    eyes = dict(incoming=base, ends=live.Reader.load(saved, pin=files[saved.name]))
    assert base.cuts == eyes["ends"].cuts
    start = perf_counter()
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        with ZipFile(root / link.INK, "x") as z:
            bank = link.Recorder(z)
            files[link.LOG] = c.rows(root / link.LOG, generate(panel, eyes, bank))
        seconds = perf_counter() - start
        files[link.INK] = c.sha(root / link.INK)
        for f in (link.LOG, link.INK):
            assert not (s.W / f).exists()
            (root / f).rename(s.W / f)
    s.finish(
        "read",
        tick,
        b,
        population=second["population"],
        weight=dict(ordinary=s.ORDINARY, ends=ends),
        files=files,
        seconds=seconds,
        cuts=eyes["incoming"].cuts,
        stored=len(bank.images.stored),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
