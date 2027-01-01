"""Unseal the references only after the browser has answered every question."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import math
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from equisymbol.open_reading.observations import display_order
from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_grid import Grid
from radial.ilm.tokens import lexicon

from . import corpus as d, emit, reserve as r, study as s
from .study import c

DETAIL = "scores.jsonl.gz"
CONDITIONS = (*s.FORMS, "companion")
COMPARISONS = ("donor", "companion", "typed")


def judge(actual, gold, lang):
    """Best reference for each question. Empty or absent is always wrong."""

    def units(x):
        return Counter(x.split() if lang == "en" else x)

    norm = d.normalized(actual or "", lang)
    options = {d.normalized(v, lang) for v in gold}
    assert options and "" not in options
    pred = units(norm)
    f1 = max(
        2 * (pred & want).total() / (pred.total() + want.total())
        for want in map(units, options)
    )
    return dict(exact=int(norm in options), f1=f1)


def distance(value, source):
    text = value["text"] if value else ""
    a, b = (d.clean(v).replace(" ", "") for v in (text, source))
    return dict(
        edits=Levenshtein.distance(text, source),
        chars=len(source),
        compact_edits=Levenshtein.distance(a, b),
        compact_chars=len(b),
        readable=int(value is not None),
    )


class Ink:
    """The declared reading, packet and original page must agree glyph by glyph."""

    def __init__(self, panel, images, packets):
        self.packets = packets
        self.images = images
        self.codec = lexicon()
        grid = Grid.load(s.W / r.GRID, panel["files"][r.GRID])
        self.letters = [grid.keys[i] if i else "\ufffc" for i in display_order(grid)[0]]
        self.index = {ch: i for i, ch in enumerate(self.letters)}
        assert self.index["\ufffc"] == 95 and self.index[" "] == 0
        self.checked = set()
        self.pages = {}
        self.figures = 0

    @lru_cache(maxsize=5)
    def image(self, label):
        data = self.images.read(label + ".png")
        assert c.digest(data) == label
        with Image.open(BytesIO(data)) as im:
            return im.convert("RGBA")

    def check_surface(self, key, m, source):
        if m is None:
            return
        if key in self.pages:
            assert self.pages[key] == m
            return
        self.pages[key] = m
        assert m["count"] == len(m["text"]) == len(m["keys"])
        assert m["keys"] == [self.index.get(ch, 95) for ch in m["text"]]
        assert m["unknown"] == m["keys"].count(95)
        if key.startswith("t"):
            assert source == m["text"] and not m.get("cuts")
            return
        page = self.image(key[1:])
        assert len(m["cuts"]) == m["count"] and m["rows"] > 0
        for (left, t, u, v, k, sep), a in zip(m["cuts"], m["keys"], strict=True):
            assert (
                0 <= left < u <= page.width
                and 0 <= t < v <= page.height
                and sep in (0, 1)
            )
            assert 0 <= k < len(self.letters) and (k == 95 or k == a)
            assert not sep or k == 0

    def check(self, rec, seen, q):
        typed = rec["arm"] == "typed"
        text = seen["passage"]
        ks = (
            ["t" + c.digest(x) for x in (text, q["text"])]
            if typed
            else ["i" + x for x in (seen["photo"], q["png"])]
        )
        assert ks == rec["inputs"]
        p = rec["p"]
        self.check_surface(ks[0], p, text)
        self.check_surface(ks[1], rec["q"], q["text"])
        if rec["status"] != "chosen":
            assert (
                rec["status"] == "unavailable" and rec["error"] and "packet" not in rec
            )
            assert "answer" not in rec
            return 0, 0
        assert rec["q"] and rec["runs"] > 0 and math.isfinite(rec["logMass"])
        assert rec["logMass"] <= 1e-5 and p["count"] + rec["q"]["count"] <= d.CAP
        key = rec["packet"]
        blob = self.packets.read(key + ".eqr")
        assert c.digest(blob) == key
        self.checked.add(key)
        pair = PairedStrip.loads(blob)
        self.figures += 1
        assert pair.original.fingerprint == rec["source"]
        assert pair.reading.fingerprint == rec["view"]
        a, b = rec["first"], rec["end"]
        assert 0 <= a < b <= p["count"] and len(pair) == b - a <= d.SPAN
        assert rec["answer"] == p["text"][a:b]
        cell = self.codec.alphabet.spelling.cell
        literal = 0
        for i, (raw, guess) in enumerate(
            zip(pair.original.cells, pair.reading.cells, strict=True), a
        ):
            if typed:
                assert raw.rgba == guess.rgba == cell(text[i]).rgba
            else:
                left, t, u, v, k, sep = p["cuts"][i]
                origin = self.image(seen["photo"]).crop((left, t, u, v))
                assert (
                    raw.width,
                    raw.height,
                ) == origin.size and origin.tobytes() == raw.rgba
                mark = raw if k == 95 else cell(self.letters[k])
                literal += int(k == 95)
                assert mark.digest == guess.digest
            assert (self.codec.known(guess) or "\ufffc") == p["text"][i]
        return len(pair), literal


def distribution(summaries):
    """Ratio of sums in each resampled set. Keep both questions from every page."""
    tags = sorted({v["group"] for v in summaries})
    ge = {v: i for i, v in enumerate(tags)}
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    counts = np.zeros((len(tags), len(CONDITIONS) + 1), np.int64)
    for v in summaries:
        counts[ge[v["group"]]] += [1] + [v["arms"][m]["exact"] for m in CONDITIONS]
    draws = rng.integers(len(tags), size=(10000, len(tags)))
    cases = counts[draws].sum(axis=1)
    totals = counts.sum(axis=0)

    def interval(num, values):
        return dict(
            mean=float(num / totals[0]),
            ci=np.quantile(values / cases[:, 0], [0.025, 0.975]).tolist(),
        )

    diff = {}
    bands = {}
    for i, k in enumerate(CONDITIONS, 1):
        bands[k] = interval(totals[i], cases[:, i])
        if k in COMPARISONS:
            changes = Counter(
                v["arms"]["print"]["exact"] - v["arms"][k]["exact"] for v in summaries
            )
            diff[k] = dict(
                gains=changes[1],
                losses=changes[-1],
                **interval(totals[1] - totals[i], cases[:, 1] - cases[:, i]),
            )
    return len(tags), bands, diff


def report(rows):
    assert len(rows) % 2 == 0
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    assert all(
        x["pid"] == y["pid"] and (x["side"], y["side"]) == (0, 1) for x, y in pairs
    )
    n, bands, diff = distribution(rows)

    def performance(k):
        a = [row["arms"][k] for row in rows]
        latency = [v["wall_ms"] for v in a]
        return dict(
            exact=sum(v["exact"] for v in a),
            rate=bands[k],
            f1=math.fsum(v["f1"] for v in a) / len(a),
            failures=Counter(v["unavailable"] for v in a if v["unavailable"]),
            both=sum(x["arms"][k]["exact"] * y["arms"][k]["exact"] for x, y in pairs),
            ms_with_cache=np.quantile(latency, [0.5, 0.95]).tolist(),
            offered_cells=sum(v["count"] for v in a),
            unclassified=sum(v["literal"] for v in a),
        )

    def optical(side):
        allv = [row[side] for row in (rows if side == "question" else rows[::2])]
        tally = Counter()
        for v in allv:
            tally.update(v)
        return dict(
            **tally,
            n=len(allv),
            intact=sum(not v["edits"] for v in allv),
            cer=tally["edits"] / tally["chars"],
            cer_no_spaces=tally["compact_edits"] / tally["compact_chars"],
        )

    arms = {k: performance(k) for k in CONDITIONS}
    passed = (
        len(pairs) >= 48
        and n >= 24
        and 10 * arms["print"]["exact"] >= 3 * len(rows)
        and all(diff[k]["ci"][0] > 0 for k in ("donor", "companion"))
    )
    return dict(
        n=len(rows),
        pairs=len(pairs),
        titles=n,
        arms=arms,
        printed_minus=diff,
        page=optical("page"),
        question=optical("question"),
        quantitative_pass=passed,
    )


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "corpus.py",
        s.R / "emit.py",
        s.R / "reserve.py",
        c.check(s.path("outputs"), pin),
        *s.TILES,
    )
    out = s.read("outputs", pin)
    model = s.read("export", out["export"])
    panel, rows, pages = emit.plan(model)
    # Check the integrity and order of both languages before accessing any target.
    assert (
        model["reservation"] == out["reservation"]
        and model["model"]["sha"] == out["sha"]
    )
    assert model["parts"]["engine"] == out["engine"]
    pred = list(s.rows(out, emit.LOG))
    seq = [emit.address(p, i, m) for p in rows for m in s.FORMS for i in (0, 1)]
    assert len(pred) == len(seq) == out["expected"] == len(pages) * 6
    lookup = {}
    with ZipFile(s.file(panel, r.PAGES)) as images, ZipFile(
        s.file(out, emit.INK)
    ) as packets:
        ink = Ink(panel, images, packets)
        for rec, case in zip(pred, seq, strict=True):
            assert all(rec[k] == v for k, v in case.items())
            pid, side, arm = case["pid"], case["side"], case["arm"]
            q = pages[pid]["items"][side]
            rec["count"], rec["literal"] = ink.check(rec, pages[case["seen"]], q)
            lookup[pid, side, arm] = rec
        assert len(ink.checked) == len(packets.namelist()) == out["packets"]
        assert ink.figures == out["counts"]["chosen"] and len(lookup) == len(seq)
    evaluations = []
    refs = list(s.rows(panel, r.REFERENCES))
    for p, ref in zip(rows, refs, strict=True):
        pid = p["pid"]
        lang = p["lang"]
        assert all(p[k] == ref[k] for k in ("group", "pid", "lang", "donor"))
        for i, (q, tgt) in enumerate(zip(p["items"], ref["values"], strict=True)):
            assert q["id"] == tgt["id"] and tgt["locs"]
            arms = {}
            for m in CONDITIONS:
                v = (
                    lookup[pid, 1 - i, "print"]
                    if m == "companion"
                    else lookup[pid, i, m]
                )
                arms[m] = dict(
                    **judge(v.get("answer"), tgt["gold"], lang),
                    unavailable=v.get("stage"),
                    count=v["count"],
                    literal=v["literal"],
                    packet=v.get("packet"),
                    wall_ms=v["ms"],
                )
            a = lookup[pid, i, "print"]
            evaluations.append(
                dict(
                    pid=pid,
                    query=q["id"],
                    lang=lang,
                    group=p["group"],
                    side=i,
                    arms=arms,
                    page=distance(a["p"], p["passage"]),
                    question=distance(a["q"], q["text"]),
                )
            )
    results = {k: report([z for z in evaluations if z["lang"] == k]) for k in s.LANG}
    for lang, x in results.items():
        print(
            lang,
            x["n"],
            {k: v["exact"] for k, v in x["arms"].items()},
            x["quantitative_pass"],
            flush=True,
        )
    s.finish(
        "score",
        t,
        b,
        outputs=pin,
        export=out["export"],
        reservation=out["reservation"],
        estimates=results,
        packets=ink.figures,
        physical_files=len(ink.checked),
        verified_answer_cells=sum(r["count"] for r in pred),
        quantitative_pass=all(v["quantitative_pass"] for v in results.values()),
        browser_verification_required=True,
        files={DETAIL: c.rows(s.W / DETAIL, evaluations)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
