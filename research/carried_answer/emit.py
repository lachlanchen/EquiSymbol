"""One question throughout, with no reference input or prompt annotation."""

from __future__ import annotations

import sys
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch

from equisymbol import responsive_page as live
from equisymbol.carried_question import extend
from research.answer_bridge import emit as link

from . import population as data
from . import study as s
from .study import c

ACTIONS = ("first", "via", "exchanged", "bare", "direct")
SETS = ("wiki", "early", "second")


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


def load(population, weights, files):
    readers = {"incoming": live.Reader.load(s.PARENT, pin=s.PIN)}
    for j, (arm, pin) in enumerate(zip(s.FITS, weights, strict=True)):
        doc = s.read(arm, pin)
        assert doc["verified"] and doc["parent"] == s.PIN and j == 0
        for k in doc["files"]:
            s.file(doc, k)
        assert s.read("course", doc["course"])["population"] == population
        dest = arm + ".json"
        idx = manifest(arm, doc)
        if (s.W / dest).exists():
            assert c.read(s.W / dest) == idx
            files[dest] = c.sha(s.W / dest)
        else:
            files[dest] = c.save(s.W / dest, idx)
        readers[arm] = live.Reader.load(s.W / dest, pin=files[dest])
    assert len({r.cuts for r in readers.values()}) == 1
    return readers


def sources(doc):
    assert doc["qualification"] and doc["verified"]
    cases = list(s.rows(doc, data.DEV))
    assert len(cases) == doc["development"]["count"] == doc["development"]["pairs"] * 2
    assert c.digest("".join(r["id"] for r in cases)) == doc["development"]["ids"]
    yield "wiki", cases, s.file(doc, data.MEDIA)
    for k, old, problems in data.previous():
        prev = data.OLDER[k][0]
        assert old["files"][data.old.INPUTS] == doc["prior"][k]["sources"]
        assert old["files"][data.old.MEDIA] == doc["prior"][k]["images"]
        rows = []
        for r in problems:
            # Explicitly discard the annotated steps and slot layout.
            rows.append(
                dict(
                    i=r["i"],
                    pair=r["pair"],
                    id=r["id"],
                    donor=r["donor"],
                    images={k: r["images"][k] for k in data.INPUTS},
                    **{k: r[k] for k in data.INPUTS},
                )
            )
        yield k, rows, prev.file(old, data.old.MEDIA)


def inputs(rows):
    for j, r in enumerate(rows):
        assert set(r) == {"id", "i", "pair", "donor", "images", *data.INPUTS}
        assert set(r["images"]) == set(data.INPUTS)
        assert r["i"] == j and r["donor"] == j ^ 1 and r["pair"] == j // 2
        assert r["together"] == r["first"] + " " + r["second"]
        assert (
            rows[j ^ 1]["second"] == r["second"]
            and rows[j ^ 1]["images"]["second"] == r["images"]["second"]
        )


def chained(eyes, receiver, p, ink, bank, opened):
    result = {}
    cache = {}
    for arm, eye in eyes.items():
        raw = ink[arm]
        if raw is None:
            result[arm] = dict(error="no_bridge")
            continue
        if receiver is None:
            result[arm] = dict(
                error="camera", reason="No question", bridge=c.digest(raw)
            )
            continue
        if raw not in cache:
            try:
                x = extend(raw, receiver)
            except ValueError as exc:
                cache[raw] = (None, str(exc))
            else:
                cache[raw] = (x, link.prepare(eyes["incoming"], p, x.packet, opened))
        x, ready = cache[raw]
        if x is None:
            result[arm] = dict(error="insertion", reason=ready, bridge=c.digest(raw))
            continue
        a = link.capture(eye, ready, bank)
        a.update(
            bridge=c.digest(raw),
            interval=[x.start, x.stop],
            size=x.length,
            submitted=bank.images.add(x.packet),
        )
        result[arm] = a
    return result


def generate(pop, eyes, bank):
    camera = eyes["incoming"]
    opened = lru_cache(4)(camera.open)
    start = perf_counter()
    for name, rows, archive in sources(pop):
        inputs(rows)
        with ZipFile(archive) as pages:
            for mode in link.VIEWS if name == "wiki" else link.VIEWS[:1]:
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
                            rows=actions,
                        )
                    bank.raw.clear()
                opened.cache_clear()


@torch.inference_mode()
def main(pin):
    tick, b = s.begin(
        "read",
        *link.dependencies(),
        *data.dependencies(),
        link.s.R / "emit.py",
        s.R / "emit.py",
        s.E / "carried_question.py",
        "tests/test_carried_question.py",
        *[s.path(v) for v in ("population", "carry", "preflight", "course")],
    )
    weights = s.read("carry", pin)
    course = s.read("course", weights["course"])
    panel = s.read("population", course["population"])
    files = {}
    eyes = load(course["population"], [pin], files)
    assert tuple(eyes) == s.ARMS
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
        population=course["population"],
        weight=pin,
        files=files,
        seconds=seconds,
        cuts=eyes["incoming"].cuts,
        stored=len(bank.images.stored),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
