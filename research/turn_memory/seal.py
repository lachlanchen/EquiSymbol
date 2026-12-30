"""Verify complete answers, cuts and previous-turn attention before opening labels."""

from functools import lru_cache
from collections import Counter
from io import BytesIO
from math import isclose, isfinite
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
from radial.ilm.paper import BookInput
from radial.stream_folio import Folio, Glyph
from equisymbol.optics import press
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s, emit as e
from .study import c

PHOTOGRAPHS = ("clean", *e.CONTROLS)
POP = (
    "index",
    "domain",
    "prior",
    "source",
    "turn",
    "media",
    "query",
    "n",
    "optical",
    "failure",
    "question",
    "ordinal",
)
LOCAL = ("context", "history", "views")
FINAL = (
    "kind",
    "word",
    "original",
    "display",
    "start",
    "stop",
    "boxes",
    "text",
    "trace",
    "bank_mass",
    "probability",
)


def same(a, b):
    assert a == b, (a, b)


def match(r, keys):
    return tuple(r.get(k) for k in keys)


def model_inputs(docs):
    h = docs["current"]["course"]
    pins = docs["current"]["parents"]
    w, f = e.model_inputs(h, pins)
    c.verify(f)
    expected = c.pins(e.bindings())
    for a, d in docs.items():
        same((d["course"], d["parents"], d["weights"], d["arm"]), (h, pins, w[a], a))
        assert all(d["bindings"].get(k) == v for k, v in (expected | f).items())
        assert set(d["profile"]) == set(e.methods(a))
        suffix = {x + ".jsonl.gz" for x in e.methods(a)} | {"packets.zip"}
        same(set(d["files"]), {"read-" + a + "/" + key for key in suffix})
        assert d["graphs"] > 0
    return h, pins, w


def open_runs(hashes):
    same(set(e.POLICIES), set(hashes))
    return {a: s.read("read-" + a, hashes[a]) for a in e.POLICIES}


def rows(doc, mode):
    return s.rows(doc, doc["stage"] + "/" + mode + ".jsonl.gz")


def matrix(data, n, image, register):
    cut = np.frombuffer(data, "<i4").reshape(n, 6)
    x, y, r, b, k, t = cut.T
    assert np.all(
        (0 <= x)
        & (x < r)
        & (r <= image.width)
        & (0 <= y)
        & (y < b)
        & (b <= image.height)
    )
    assert np.all((k >= -1) & (k < len(register))) and np.all((t == 0) | (t == 1))
    for j in t.nonzero()[0]:
        gray = np.asarray(image.crop(cut[j, :4].tolist()).convert("L"))
        assert k[j] == 0 and gray.min() >= 224 and gray.sum() >= 245 * gray.size
    return cut


def replay(arm, r, read, previous):
    n, q = r["n"], r["context"]
    plan = e.live.ws.m.windows(n, q)
    if arm == "joint":
        best = e.live.ws.m.combine(plan, q, r["views"])
        same((best.left, best.right, None), (r["start"], r["stop"], r["word"]))
        assert r["bank_mass"] is None and "trace" not in r
        assert isclose(best.probability, r["probability"], rel_tol=1e-11, abs_tol=1e-15)
        return
    values = []
    for win, (h, a) in zip(plan, r["views"], strict=True):
        v = np.frombuffer(read(h), "<f4")
        points = np.frombuffer(read(a), "<f4").reshape(win.stop - win.first, 4)
        assert len(v) == e.live.EXTRAS and abs(v[1 + e.live.law.WORDS :]).max() <= 4
        # Each endpoint lies inside the original input view. Masked losses
        # never enter this replay. Every saved entry belongs to a legal start.
        length = points[:, 3]
        assert np.all((length >= 0) & (length < 96) & (length == np.floor(length)))
        assert np.all(length + np.arange(win.first, win.stop) < win.end)
        assert np.all(points[:, 1] + 1e-5 >= points[:, 2])
        assert abs(np.exp(points[:, 1].astype(np.float64)).sum() - 1) < 1e-4
        values.append((v, points))
    mode = r["mode"]
    active = arm == "motion" and mode not in ("neutral", "cleared")
    state = previous if active else None
    if state is not None and mode == "reverse":
        state = state[::-1]
    k = e.live.decision(plan, values, state)
    same((r["start"], r["stop"], r["word"]), (k.left, k.right, k.word))
    assert isclose(k.probability, r["probability"], rel_tol=1e-10, abs_tol=1e-14)
    assert isclose(k.bank_mass, r["bank_mass"], rel_tol=1e-10, abs_tol=1e-14)
    a = np.frombuffer(read(r["trace"]), "<f8").reshape(2, n)
    assert np.allclose(a[0], k.location, rtol=1e-11, atol=1e-15)
    assert np.allclose(a[1], k.change, rtol=1e-10, atol=1e-12)
    if state is None:
        assert not a[1].any()
    assert abs(a[0].sum() - 1) < 1e-11 and a[0].min() >= 0
    return a[0]


def pixels(r, get, bank, register, typed, image, cuts):
    a = get(r["original"])
    b = get(r["display"])
    assert not (a.corrections or b.corrections)
    same((len(a.ink), len(b.ink)), (r["length"], r["length"]))
    assert 1 <= r["length"] <= 96
    same((len(b.unidentified), len(b.addresses)), (r["unreadable"], r["symbols"]))
    same(None if b.unidentified else "".join(b.characters), r["text"])
    i, j = r["start"], r["stop"]
    if r["word"] is not None:
        assert r["kind"] == "bank" and 0 <= r["word"] < 8
        assert (i, j, r["boxes"]) == (None, None, None)
        same(r["display"], r["original"])
        same(bank[r["word"]], r["display"])
    else:
        assert r["kind"] == "quote" and 0 <= i < j <= r["n"] and j - i == r["length"]
        if typed:
            assert r["boxes"] is None and cuts is None
            assert a.ink == b.ink == Folio(typed.cells[i:j])
        else:
            box = cuts[i:j, :4].tolist()
            same(box, r["boxes"])
            cells = tuple(Glyph.from_image(image.crop(x)) for x in box)
            visible = tuple(
                register[q] if q >= 0 else g
                for q, g in zip(cuts[i:j, 4], cells, strict=True)
            )
            assert a.ink.cells == cells and b.ink.cells == visible
    return len(b.ink)


def common_scores(base, r, read, previous, log):
    """Replay the intervention on the intact logits too. No grade or output tolerance."""
    same(match(base, POP + LOCAL[:2]), match(r, POP + LOCAL[:2]))
    values = []
    observed = 0.0
    for (h, k), (u, v) in zip(base["views"], r["views"], strict=True):
        same(h, u)
        a = np.frombuffer(read(k), "<f4").reshape(-1, 4)
        b = np.frombuffer(read(v), "<f4").reshape(-1, 4)
        assert a.shape == b.shape
        assert np.array_equal(a[:, 0], b[:, 0]) and np.array_equal(a[:, 3], b[:, 3])
        drift = np.abs(a[:, 1:3].astype(float) - b[:, 1:3])
        observed = max(observed, float(drift.max()))
        assert observed <= 2.0**-18
        log["different_floats"] += int(np.count_nonzero(drift))
        values.append((np.frombuffer(read(h), "<f4"), a))
    log["score_pairs"] += 1
    log["score_drift"] += int(observed != 0.0)
    log["maximum_absolute"] = max(observed, log["maximum_absolute"])
    state = previous[::-1] if previous is not None and r["mode"] == "reverse" else None
    use = e.live.decision(e.live.ws.m.windows(r["n"], r["context"]), values, state)
    same((use.left, use.right, use.word), (r["start"], r["stop"], r["word"]))
    # The transition state is the page focus, independent of the reductions.
    location, change = np.frombuffer(read(r["trace"]), "<f8").reshape(2, r["n"])
    assert np.array_equal(location, use.location)
    assert np.array_equal(change, use.change)
    log["largest_probability_difference"] = max(
        log["largest_probability_difference"],
        abs(use.probability - r["probability"]),
        abs(use.bank_mass - r["bank_mass"]),
    )
    if previous is None:
        same(match(r, FINAL[:-2]), match(base, FINAL[:-2]))
        log["first_identical"] += 1
    log["same_decision"] += 1


def inspect(d, register, printer):
    arm = d["arm"]
    bb = d["weights"]["bank"]
    seen = set()
    ledger = {}
    before = {}
    optical = {}
    token = lexicon()
    with ZipFile(s.file(d, d["stage"] + "/packets.zip")) as archive:

        def read(h):
            value = archive.read(h)
            assert c.digest(value) == h
            seen.add(h)
            return value

        @lru_cache(maxsize=128)
        def decode(h):
            return Carrier.receive(token, read(h))

        for mode in e.methods(arm):
            log = Counter()
            clock = []
            captures = []
            outputs = iter(rows(d, mode))
            for page, (row, index, paper, queries) in enumerate(e.cases(mode)):
                media = c.digest(paper) if paper is not None else None
                field = crop = glyphs = previous = last = n = None
                count = 0
                pixels_id = None
                for j, query in enumerate(queries):
                    r = next(outputs)
                    u = (row["index"], j)
                    same(
                        match(r, ("mode",) + POP[:7]),
                        (
                            mode,
                            row["index"],
                            row["domain"],
                            row["prior"],
                            index,
                            j,
                            media,
                            c.digest(query),
                        ),
                    )
                    assert (
                        isfinite(r["capture"])
                        and r["capture"] >= 0
                        and isfinite(r["elapsed"])
                        and r["elapsed"] >= 0
                    )
                    if not j:
                        n = r["n"]
                        captures.append(r["capture"])
                    else:
                        same(r["n"], n)
                        assert r["capture"] == 0
                    clock.append(r["elapsed"])
                    if r["failure"] is not None:
                        assert not set(FINAL).intersection(r)
                        assert r["failure"] == "printer" or r["failure"].startswith(
                            ("query/", "source/")
                        )
                        log["failure"] += 1
                        count = 0
                        previous = last = None
                        continue
                    assert 1 <= n <= 4096 and 0 < r["probability"] <= 1.00001
                    assert 1 <= r["question"] <= 256 and r["elapsed"] > 0
                    if isinstance(query, str):
                        same(r["question"], len(query))
                    if mode == "typed":
                        if glyphs is None:
                            glyphs = printer.stream(paper).blind().visual.strip_labels()
                            same(n, len(glyphs))
                        assert not r["optical"]
                    elif field is None:
                        with Image.open(BytesIO(paper)) as p:
                            crop = p.convert("RGBA")
                        field = matrix(read(r["optical"]), n, crop, register)
                        pixels_id = r["optical"]
                        log["paper_marks"] += n
                        log["added_gaps"] += int(field[:, 5].sum())
                    else:
                        same(pixels_id, r["optical"])
                    placed = (
                        arm in ("words", "motion")
                        and mode != "cleared"
                        and last is not None
                        and last + r["question"] < 256
                    )
                    expected = r["question"] + (last + 1 if placed else 0)
                    same(
                        (r["ordinal"], r["history"], r["context"]),
                        (count + 1, placed, expected),
                    )
                    if mode == "clean":
                        optical[u] = (n, pixels_id)
                        if arm == "motion":
                            before[u] = r
                    elif mode in e.CONTROLS:
                        base = before[u]
                        same(match(r, POP), match(base, POP))
                        if mode != "cleared" or count == 0:
                            common_scores(base, r, read, previous, log)
                        if r["display"] != base["display"]:
                            log["moved"] += 1
                    log["marks"] += pixels(r, decode, bb, register, glyphs, crop, field)
                    previous = replay(arm, r, read, previous)
                    last = r["question"]
                    count += 1
                    log[r["kind"]] += 1
                    log["unreadable"] += int(r["text"] is None)
                    log["history"] += int(placed)
                    log["views"] += len(r["views"])
                if (page + 1) % 100 == 0:
                    print(arm, mode, page + 1, len(clock), log["marks"], flush=True)
            assert next(outputs, None) is None
            pre = d["profile"][mode]
            same((len(clock), len(captures)), (pre["total"], pre["pages"]))
            same(len(clock), 400 if mode == "archive" else 7983)
            for k in ("bank", "quote", "failure", "unreadable"):
                same(log[k], pre["counts"].get(k, 0))
            for stat, values in (("turns", clock), ("capture", captures)):
                assert isclose(sum(values), pre[stat], rel_tol=1e-12)
            ledger[mode] = dict(log)
        same(len(seen), d["unique"])
        same(len(archive.namelist()), len(seen))
        assert set(archive.namelist()) == seen
        same(sum(x.file_size for x in archive.infolist()), d["raw"])
    return ledger, optical


def main(*pins):
    t, b = s.begin(
        "seal",
        *e.bindings(),
        s.R / "seal.py",
        "equisymbol/optics.py",
        *[s.path("read-" + a) for a in e.POLICIES],
    )
    assert __debug__
    hashes = dict(zip(e.POLICIES, pins, strict=True))
    runs = open_runs(hashes)
    course, parents, w = model_inputs(runs)
    printer = BookInput("trained")
    register = printer.stream(" ").blind().cells + press().cells
    checks = {}
    reference = None
    for arm, run in runs.items():
        checks[arm], field = inspect(run, register, printer)
        if reference is None:
            reference = field
        else:
            assert field == reference
    s.finish(
        "seal",
        t,
        b,
        runs=hashes,
        course=course,
        parents=parents,
        weights=w,
        superseded_check_log="f998f2f443f3ac9fd37713db1044e6d4eb7b9af82b730109ecc20304ecaa405f",
        cases=len(reference),
        audit=checks,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
