"""Bind the full set of sources, answers and proposed highlights before scoring."""

from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
from PIL import Image
import numpy as np

from equisymbol import marked_support as action
from research.turn_memory import seal as verify
from research.turn_memory.seal import BookInput, Carrier, Folio, Glyph, lexicon, press
from . import study as s, emit as e
from .study import c, previous

DEST = "support"
ROWS = DEST + "/locations.jsonl.gz"
GLYPHS = DEST + "/glyphs.zip"


def runs(baseline, measurements):
    assert set(measurements) == set(s.TREATMENTS)
    panels = {arm: s.read("read-" + arm, measurements[arm]) for arm in s.TREATMENTS}
    parents = panels["flat"]["parents"]
    parts, files, words = e.inputs(baseline, parents)
    expected = c.pins(e.bindings()) | files
    for arm, doc in panels.items():
        assert (
            doc["arm"] == arm
            and doc["baseline"] == baseline
            and doc["parents"] == parents
        )
        assert doc["weights"] == parts[arm] and doc["graphs"] > 0
        assert doc["course"] == words["course"] and set(doc["profile"]) == set(s.MEDIA)
        assert all(doc["bindings"].get(k) == h for k, h in expected.items())
        assert set(doc["files"]) == {
            doc["stage"] + "/" + k
            for k in ["packets.zip", *(m + ".jsonl.gz" for m in s.MEDIA)]
        }
    all_runs = {"words": words, **panels}
    for arm, doc in all_runs.items():
        for k in doc["files"]:
            directory(arm).file(doc, k)
    return all_runs


def directory(arm):
    return previous if arm == "words" else s


def rows(arm, doc, mode):
    return directory(arm).rows(doc, doc["stage"] + "/" + mode + ".jsonl.gz")


def bundle(arm, doc):
    return ZipFile(directory(arm).file(doc, doc["stage"] + "/packets.zip"))


def direct(weights, hit):
    # Independent summation over every sliding window, without subtracting prefixes.
    best = (-1.0, 0, 0)
    for n in range(1, min(len(weights), action.LIMIT) + 1):
        score = np.convolve(weights, np.ones(n), "valid") / np.sqrt(n)
        i = int(score.argmax())
        best = max(best, (float(score[i]), -i, -n))
    err = abs(best[0] - hit.utility)
    assert err < 2e-13
    if hit.gap is not None and hit.gap > 1e-12:
        assert (-best[1], -best[2]) == (hit.start, hit.stop - hit.start)
    return err


def stamps(pdf, boxes, lo, hi, typed):
    if typed is not None:
        return Folio(typed.cells[lo:hi])
    return Folio(
        tuple(Glyph.from_image(pdf.crop(b[:4].tolist())) for b in boxes[lo:hi])
    )


def highlights(arm, doc, save, report, images):
    token = lexicon()
    printer = BookInput("trained")
    alphabet = printer.stream(" ").blind().cells + press().cells
    with bundle(arm, doc) as payload:
        seen = set()

        def read(h):
            packet = payload.read(h)
            assert c.digest(packet) == h
            seen.add(h)
            return packet

        @lru_cache(maxsize=128)
        def word(h):
            return Carrier.receive(token, read(h))

        for mode in s.MEDIA:
            costs = []
            glyph_cost = []
            counts = Counter()
            tested = {}
            answers = iter(rows(arm, doc, mode))
            for origin, donor, paper, questions in e.old.cases(mode):
                x = origin["index"]
                observed = typed = crop = None
                if mode == "typed":
                    typed = printer.stream(paper).blind().visual.strip_labels()
                elif paper is not None:
                    with Image.open(BytesIO(paper)) as im:
                        crop = im.convert("RGBA")
                address = None if paper is None else c.digest(paper)
                last = None
                for j, q in enumerate(questions):
                    r = next(answers)
                    assert (
                        r["mode"],
                        r["index"],
                        r["source"],
                        r["domain"],
                        r["turn"],
                        r["media"],
                        r["query"],
                    ) == (mode, x, donor, origin["domain"], j, address, c.digest(q))
                    public = dict(
                        arm=arm,
                        mode=mode,
                        index=x,
                        turn=j,
                        trace=r.get("trace"),
                        optical=r["optical"],
                        actual=r.get("original"),
                        key=address,
                        display=r.get("display"),
                    )
                    if r["failure"] is not None:
                        assert not set(verify.FINAL).intersection(r)
                        last = None
                        counts["failure"] += 1
                        yield dict(public, failure=r["failure"])
                        continue
                    assert 0 < r["n"] <= 4096 and r["question"] == len(q)
                    known = last is not None and last + len(q) < 256
                    assert (r["history"], r["context"]) == (
                        known,
                        len(q) + (last + 1 if known else 0),
                    )
                    last = len(q)
                    if typed is None:
                        if observed is None:
                            observed = verify.matrix(
                                read(r["optical"]), r["n"], crop, alphabet
                            )
                        assert c.digest(observed.tobytes()) == r["optical"]
                    else:
                        assert len(typed) == r["n"] and r["optical"] is None
                    state = (r["n"], r["optical"])
                    assert images.setdefault((mode, x), state) == state
                    verify.pixels(
                        r, word, doc["weights"]["bank"], alphabet, typed, crop, observed
                    )
                    p = verify.replay("words", r, read, None)
                    tick = perf_counter()
                    interval = action.select(p)
                    costs.append(perf_counter() - tick)
                    start = perf_counter()
                    ink = stamps(crop, observed, interval.start, interval.stop, typed)
                    packet = Carrier.make(token, ink)
                    glyph_cost.append(perf_counter() - start)
                    assert len(ink) == interval.stop - interval.start
                    assert not packet.corrections and packet.ink == ink
                    if interval.gap is not None and interval.gap <= 1e-12:
                        counts["near"] += 1
                    if r["domain"] not in tested:
                        tested[r["domain"]] = dict(
                            index=x, turn=j, error=direct(p, interval)
                        )
                    counts["committed"] += 1
                    counts["marked"] += len(ink)
                    counts[r["kind"]] += 1
                    yield dict(
                        public,
                        failure=None,
                        **asdict(interval),
                        glyphs=save(packet.payload),
                    )
                if (x + 1) % 100 == 0:
                    print(arm, mode, x + 1, counts["committed"], flush=True)
            assert next(answers, None) is None
            assert (
                counts["committed"] + counts["failure"]
                == doc["profile"][mode]["total"]
                == 7983
            )
            assert len(tested) == 5
            counts["pages"] = 500
            report[mode] = dict(
                counts=dict(counts),
                sample=tested,
                select=sum(costs),
                serialize=sum(glyph_cost),
                median=float(np.median(costs)),
                p95=float(np.percentile(costs, 95)),
                glyph_median=float(np.median(glyph_cost)),
            )
        if arm != "words":
            assert len(seen) == doc["unique"] == len(payload.namelist())
            assert sum(x.file_size for x in payload.infolist()) == doc["raw"]


def main(baseline, *pins):
    t, b = s.begin(
        "seal",
        *e.bindings(),
        previous.R / "seal.py",
        s.R / "seal.py",
        *[s.path("read-" + u) for u in s.TREATMENTS],
        "equisymbol/optics.py",
    )
    assert __debug__
    measurements = dict(zip(s.TREATMENTS, pins, strict=True))
    jobs = runs(baseline, measurements)
    assert not (s.W / DEST).exists()
    report = {}
    images = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        target = Path(tmp) / DEST
        target.mkdir()
        with ZipFile(Path(tmp) / GLYPHS, "x") as f:
            save = e.old.Payloads(f)

            def cases():
                for arm in s.READERS:
                    report[arm] = {}
                    yield from highlights(arm, jobs[arm], save, report[arm], images)

            files = {ROWS: c.rows(Path(tmp) / ROWS, cases())}
        files[GLYPHS] = c.sha(Path(tmp) / GLYPHS)
        target.rename(s.W / DEST)
    size = sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file())
    assert 0 < size < 23 << 30
    s.finish(
        "seal",
        t,
        b,
        baseline=baseline,
        measurements=measurements,
        files=files,
        marking=report,
        distinct=len(save.seen),
        byte_count=size,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
