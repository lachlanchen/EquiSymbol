"""Recover every answer from its packet before referring to any reviewed key."""

import math
from collections import Counter
import sys
from zipfile import ZipFile

import numpy as np
from radial.stream_folio import Folio
from research.scan_alphabet import seal as previous
from equisymbol.visual_dialogue import letterpress
from . import capture as src
from .capture import d, c, app, fit, prior
from .data import model


FREEZE = d.E / "freeze.json"
ARMS = ("paired", "shift", "compact")


def verify_plan(plan, size):
    sites = np.asarray(plan["sites"], float)
    orders = np.asarray(plan["order"], float)
    scope = np.asarray(plan["scope"], float)
    assert sites.shape == (size, 3) and orders.shape == (7,) and scope.shape == (6,)
    for law in (scope, orders, sites):
        assert (law >= 0).all() and np.isfinite(law).all()
        assert np.allclose(law.sum(0), 1, rtol=0, atol=5e-6)
    reverse = plan["inversion"]
    assert 0 <= reverse <= 1
    assert plan["location"] == model.LOC[scope.argmax()]
    assert tuple(plan["units"]) == model.UNITS[orders.argmax()]
    # Independent integration over all pairs of glyph locations.
    left = sites[:, 0]
    right = sites[:, 1:]
    i = np.arange(size)
    w = 1.0 * (i[:, None] < i[None, :]) + 0.5 * (i[:, None] == i[None, :])
    prob = left @ (w @ right)
    p = (1 - reverse) * prob + reverse * (1 - prob)
    totals = orders[3:].reshape(2, 2).sum(1)
    error = float(abs(orders[3::2] - p * totals).max())
    assert error < 5e-6
    return error


def resolve(plan, leaf, named, compact):
    n = len(leaf.items)
    if leaf.status != "ready":
        assert not n and named is None
        return leaf.status, []
    pos = 0 if compact else plan["location"]
    if pos:
        pos = pos - 1 if pos > 0 else n + pos
        if not 0 <= pos < n:
            return "outside_column", []
        chosen = [pos]
    else:
        if named is None:
            return "unresolved", []
        chosen = named["indices"]
        info = named["search"]
        assert info["resolved"] and named["scheme"] == "mass"
        assert info["ids"] == chosen and len(chosen) == named["count"]
        assert math.isclose(named["answer_mass"], info["mass"], abs_tol=1e-14)
        drawings = Folio(tuple(leaf.items[j].original.anonymous() for j in chosen))
        assert named["image"] == drawings.fingerprint
    return "selected" if chosen else "empty", chosen


def check_reply(row, arm, leaf, cells, frozen, alphabet):
    plan = row["plan"]
    state, ids = resolve(plan, leaf, row["named"], arm == "compact")
    order = ["drawing"] if arm == "compact" else plan["units"]
    rec = row[arm]
    assert rec["selected"] == ids
    needed = []
    for j in ids:
        for key in order:
            k = (j + int(key != "drawing" and arm == "shift")) % len(leaf.items)
            source = leaf.items[k]
            if key == "type" and (source.reading is None or source.strip is None):
                state = "unreadable_caption"
                break
            if key == "label" and source.strip is None:
                state = "no_caption"
                break
            needed.append((key, k, source))
        if state != "selected":
            break
    assert state == rec["status"]
    if state not in ("selected", "empty"):
        assert (
            cells is None
            and rec["stop"] == state
            and not rec["length"]
            and not rec["runs"]
        )
        return
    assert (
        cells is not None and rec["length"] == len(cells) and rec["stop"] == "complete"
    )
    offset = 0
    for run, (key, k, item) in zip(rec["runs"], needed, strict=True):
        n = run["cells"]
        chunk = Folio(cells.cells[offset : offset + n])
        assert n == len(chunk) > 0 and run["address"] == k
        assert (
            run["kind"] == key
            and run["start"] == offset
            and chunk.fingerprint == run["image"]
        )
        if key == "type":
            assert chunk == frozen[item.reading]
            chars = letterpress.read(chunk, alphabet)
            assert run["text"] == (None if None in chars else "".join(chars))
        else:
            cropped = item.original if key == "drawing" else item.strip
            assert chunk.cells == (cropped.anonymous(),)
        offset += n
    assert offset == len(cells)


def read_outputs(pin, paper):
    card = c.read(src.OUT, pin)
    assert card["weights"] == paper
    c.verify(card["bindings"])
    assert src.bindings(paper, card["bindings"][str(src.SCAN)]) == card["bindings"]
    assert set(card["files"]) == set(src.FILES)
    for name, sha in card["files"].items():
        c.check(src.H / name, sha)
    return card


def panels(card):
    def read(name):
        return c.consume(src.H / name, card["files"][name])

    jobs = read(src.ANSWERS)
    frames = read(src.CAMERA)
    for (old, i, source), frame in zip(
        src.sources(card["bindings"]), frames, strict=True
    ):
        assert (
            frame["prior"] == old
            and frame["page"] == i
            and source["png"] == frame["source"]
        )
        responses = []
        for j in range(8 if old else 30):
            turn = next(jobs)
            assert (turn["prior"], turn["page"], turn["request"]) == (old, i, j)
            responses.append(turn)
        yield source, frame, responses
    assert next(jobs, None) is None


def seal(pin, paper):
    t = c.start()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    record = read_outputs(pin, paper)
    bindings = {
        str(src.OUT): pin,
        str(fit.FIT): paper,
        **c.pins((d.R / "seal.py", prior.d.R / "seal.py")),
    }
    tally = Counter()
    maxima = 0.0
    # Rebuild the full independent alphabet at verification, even for classes
    # never selected on any page.
    alphabet = letterpress.alphabet()
    printed = {s: app.ink.typeset(s) for s in record["labels"] if s is not None}
    distinct = set()
    seen = set()
    with ZipFile(src.H / src.ARCHIVE) as z:
        for (source, frame, rows), (old, i, pics) in zip(
            panels(record), src.prompts(record["bindings"]), strict=True
        ):
            assert (old, i) == (frame["prior"], frame["page"])
            image = d.plates.acquire(source)
            leaf = previous.reconstruct(image, frame["camera"], "compact")
            for item in leaf.items:
                assert item.reading in record["labels"]
            tally["prior" if old else "new"] += 1
            for row, pic in zip(rows, pics, strict=True):
                assert pic.fingerprint == row["ink"]
                maxima = max(maxima, verify_plan(row["plan"], len(pic)))
                for arm in ARMS:
                    digest = row[arm]["packet"]
                    cells = previous.receive(z, seen, digest).ink if digest else None
                    check_reply(row, arm, leaf, cells, printed, alphabet)
                    if digest:
                        distinct.add(digest)
                    tally[arm] += 1
                    tally[arm + "_complete"] += int(digest is not None)
            if (i + 1) % 16 == 0:
                print("verified", old, i + 1, round(maxima, 11), len(seen), flush=True)
        assert len(z.namelist()) == len(seen) == record["packets"] and seen == distinct
        assert {h + ".eqg" for h in seen} == set(z.namelist())
    assert tally["prior"] == tally["new"] == 64
    assert all(tally[arm] == record["responses"] == 2432 for arm in ARMS)
    read_outputs(pin, paper)
    freeze = dict(
        bindings=bindings,
        output=pin,
        fit=paper,
        verified=tally,
        packets=len(seen),
        quadratic_max_error=maxima,
        files=record["files"],
        cost=c.cost(t),
    )
    print("freeze", c.save(FREEZE, freeze), freeze["verified"], maxima, freeze["cost"])


def authorize(pin):
    state = c.read(FREEZE, pin)
    c.verify(state["bindings"])
    assert state["verified"]["new"] == state["verified"]["prior"] == 64
    assert all(state["verified"][arm] == 2432 for arm in ARMS)
    record = read_outputs(state["output"], state["fit"])
    assert record["files"] == state["files"] and record["packets"] == state["packets"]
    return record


if __name__ == "__main__":
    seal(*sys.argv[1:])
