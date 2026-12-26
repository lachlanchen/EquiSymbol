"""Reconstruct pictures by cutting the submitted pages and reading the closed output files.

This implementation does not call the numerical grader. It authenticates the
bindings, title, positions, raw displayed glyphs and matched statistics.
"""

from __future__ import annotations
from contextlib import ExitStack
from collections import Counter
import sys
import math
import unicodedata
from zipfile import ZipFile
import numpy as np
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import atlas_book, volume, ink
from research.visual_dialogue import common as c
from . import study as s, review


def normalize(value):
    return unicodedata.normalize("NFKC", " ".join(value.split())).casefold()


def cells(tab):
    page, positions = tab.render()
    marks = [Glyph.from_image(page.crop(box)) for box in positions]
    assert marks == [p.ink for p in tab.rows]
    return dict(rgb=ink.visual_hash(page), slots=[p.digest for p in marks]), marks


def ballot_status(vote):
    return vote["grade"] == "whole"


def verify_answer(payload, correct_page, reference, actual, reported, fetch):
    if payload is None:
        assert not reported["whole"] and reported["stop"] == "absent" and actual is None
        return False
    assert actual is not None
    page, tiles = actual
    assert payload["input"] == page
    same = correct_page == page
    x = payload["answer"]
    answer = fetch(x["packet"])
    marks = []
    addresses = []
    buf = bytearray()
    position = 0
    valid = True
    alphabet = lexicon().alphabet.spelling
    # Each supplied page has a physically unique mark in each slot.
    for run in x["record"]["parts"]:
        n = run["cells"]
        strip = Folio(answer.cells[position : position + n])
        position += n
        if "mark" in run:
            assert n == 1
            glyph = strip.cells[0]
            idx = tiles.index(glyph) + 1
            assert glyph.digest == run["mark"]
            marks.append(glyph)
            addresses.append(idx)
        else:
            octets = alphabet.bytes(strip)
            assert octets.hex() == run["bytes"]
            try:
                assert octets.decode("utf-8") == run["text"]
            except UnicodeDecodeError:
                valid = False
                assert run["text"] is None
            buf.extend(octets)
    assert position == len(answer.cells) and addresses == [
        r[1] for r in payload["sites"]
    ]
    nletters = sum(map(str.isalpha, buf.decode("utf-8", errors="replace")))
    if valid:
        assert reported["letters"] == nletters
    end = x["record"]["boundaries"][-1][0]
    stop = end if end in ("close", "stop") else "cap"
    exact = marks == reference
    finished = valid and nletters >= 8 and stop != "cap" and same and exact
    facts = dict(
        page=same,
        exact=exact,
        valid=valid,
        two=len(marks) == 2,
        unordered=Counter(g.digest for g in marks)
        == Counter(g.digest for g in reference),
        indices=addresses
        == [correct_page["slots"].index(q.digest) + 1 for q in reference],
        whole=finished,
        stop=stop,
        malformed=not valid,
        wording=valid and nletters >= 8,
        available=True,
    )
    assert all(reported[k] == v for k, v in facts.items()), (facts, reported)
    return finished


def diff(x, y):
    delta = [int(a) - int(b) for a, b in zip(x, y, strict=True)]
    n = len(x)
    # Redraw the same integers, then sum gains and losses separately.
    rand = np.random.default_rng(1200491)
    indices = rand.integers(0, n, 10000 * n)
    gain = np.take([int(d == 1) for d in delta], indices)
    loss = np.take([int(d == -1) for d in delta], indices)
    vals = np.sort(np.sum((gain - loss).reshape(-1, n), axis=1) / n)

    def endpoint(f):
        at = f * (len(vals) - 1)
        i = math.floor(at)
        return vals[i] + (at - i) * (vals[i + 1] - vals[i])

    return dict(
        n=n,
        wins=delta.count(1),
        losses=delta.count(-1),
        mean=sum(delta) / n,
        lower=endpoint(0.025),
        upper=endpoint(0.975),
    )


def verify_pool(a, report):
    assert len(a) == report["entries"]
    ts = [t for r in a for t in r["turns"]]
    scores = {}
    for k in ("title_valid", "spelling", "lookup_spelling", "opened", "page"):
        assert sum(1 for t in ts if t[k]) == report["titles"][k]
    assert (
        sum(all(t["page"] for t in row["turns"]) for row in a)
        == report["titles"]["both"]
    )
    for m in ("ink", "original"):
        for v in ("actual", "supplied", "moved"):
            pts = [t["methods"][m][v] for t in ts]
            tab = report["methods"][m][v]
            by_heading = [
                p["whole"] and q["whole"]
                for p, q in zip(pts[::2], pts[1::2], strict=True)
            ]
            scores[m, v] = by_heading
            assert sum(by_heading) == tab["both"]
            assert (
                len(pts) == tab["n"] and Counter(q["stop"] for q in pts) == tab["stops"]
            )
            for key in tab.keys() - {"n", "stops", "both", "en", "zh"}:
                assert sum(q[key] for q in pts) == tab[key]
            assert [sum(q["whole"] for q in g) for g in (pts[::2], pts[1::2])] == [
                tab["en"],
                tab["zh"],
            ]
        q = [t["methods"][m]["actual"] for t in ts[:16]]
        voted = report["methods"][m]["review"]
        assert (
            len(q) == voted["n"] == 16
            and Counter(t["meaning"] for t in q) == voted["counts"]
        )
        assert sum(t["joint"] for t in q) == voted["joint"]
        for r, what in (("meaning", "both"), ("joint", "both_joint")):
            assert (
                sum(
                    x[r] == y[r] == ("whole" if r == "meaning" else True)
                    for x, y in zip(q[::2], q[1::2], strict=True)
                )
                == voted[what]
            )
        left = {i for i, b in enumerate(scores[m, "actual"]) if b}
        right = {i for i, b in enumerate(scores[m, "moved"]) if b}
        checks = report["methods"][m]["retention"]
        assert checks["n"] == len(left) and checks["retained"] == len(left & right)
        assert checks["passes"] == (
            len(left) >= len(a) / 2 and len(left & right) > len(left) / 2
        )
    for v, official in report["paired"].items():
        estimate = diff(scores["ink", v], scores["original", v])
        assert set(estimate) == set(official) and all(
            abs(estimate[k] - official[k]) < 1e-13 for k in estimate
        )


def main(pin):
    start = s.begin("recount")
    report = s.read("result", pin)
    b = s.read("review", report["review"])
    reservation = s.read("mask", b["mask"])
    ballots = review.load(reservation, b["ballot"])
    closure = s.read("sealed", reservation["sealed"])
    run = s.read("write", closure["write"])
    prep = s.read("data", run["data"])

    def rows(file, h):
        return c.consume(s.W / (file + ".jsonl.gz"), h)

    joined = list(rows("joined", report["rows"]))
    measures = Counter()
    with ExitStack() as stack:
        books = {
            p: stack.enter_context(atlas_book.open_book(k))
            for p, k in (("sign", "commons"), ("word", "fit"))
        }
        z = stack.enter_context(ZipFile(c.check(s.W / "packets.zip", run["archive"])))

        def fetch(key):
            raw = z.read(key + ".eqg")
            assert c.digest(raw) == key
            pkt = Carrier.receive(lexicon(), raw)
            assert not pkt.corrections
            return pkt.ink

        for src, out, expected, result in zip(
            rows("sources", prep["sources"]),
            rows("answers", run["outputs"]),
            rows("targets", prep["references"]),
            joined,
            strict=True,
        ):
            assert src["rank"] == result["rank"] == out["rank"] == expected["rank"]
            assert src["index"] == result["index"] and src["pool"] == result["pool"]
            book = books[src["pool"]]
            sheet = volume.table(book, book.lookup(src["title"]))[0]
            public = cells(sheet)
            moved = cells(sheet.rotated())
            assert (
                public[0] == src["supplied"]
                and moved[0] == src["moved"]
                and moved[1] == public[1][1:] + public[1][:1]
            )
            fields = {
                q.field: g
                for q, g in zip(sheet.rows, public[1], strict=True)
                if len(q.addresses) == 1
            }
            if src["pool"] == "sign":
                order = [a for a in atlas_book.STAGES if a in fields]
                assert [order[0], order[-1]] == expected["fields"]
            ref = [fields[k] for k in expected["fields"]]
            assert [g.digest for g in ref] == expected["marks"]
            for i, (resp, vote) in enumerate(
                zip(out["turns"], result["turns"], strict=True)
            ):
                measures["titles"] += 1
                rec = resp["title"]["record"]
                name = rec["text"] if rec["valid"] else None
                assert vote["spelling"] == (name == src["title"]) and vote[
                    "lookup_spelling"
                ] == (normalize(name or "") == normalize(src["title"]))
                turned = book.lookup(name) if name is not None else None
                actual = None
                if turned is not None:
                    try:
                        actual = cells(volume.table(book, turned)[0])
                    except ValueError:
                        assert resp["status"] == "unprintable"
                assert vote["opened"] == (actual is not None) and vote["page"] == (
                    actual is not None and actual[0] == public[0]
                )
                for arm in ("original", "ink"):
                    for view, tab in (
                        ("actual", actual),
                        ("supplied", public),
                        ("moved", moved),
                    ):
                        graded = vote["methods"][arm][view]
                        actual_whole = verify_answer(
                            resp["methods"][arm][view],
                            (moved if view == "moved" else public)[0],
                            ref[::-1] if i else ref,
                            tab,
                            graded,
                            fetch,
                        )
                        measures["logical"] += 1
                        if src["index"] < 8 and view == "actual":
                            mark = ballots[graded["card"]]
                            assert graded["meaning"] == mark["grade"] and graded[
                                "joint"
                            ] == (actual_whole and ballot_status(mark))
                            measures["readings"] += 1
    assert (
        measures["readings"] == 64
        and measures["titles"] == prep["requests"]
        and measures["logical"] == 6 * measures["titles"]
    )
    for p in ("sign", "word"):
        verify_pool([x for x in joined if x["pool"] == p], report["pools"][p])
    assert report["decision"]["improvement"] == all(
        d["paired"]["actual"]["lower"] > 0 for d in report["pools"].values()
    )
    for m in ("original", "ink"):
        assert report["decision"]["useful"][m] == all(
            d["methods"][m]["retention"]["passes"] for d in report["pools"].values()
        )
    s.publish(
        "recount",
        start,
        report["bindings"] | s.bind(s.path("result"), s.R / "recount.py"),
        result=pin,
        passed=True,
        measurements=measures,
        intervals=6,
        shared="Source pages, vocabulary, packet decoder and sealed votes",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
