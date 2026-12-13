"""Reopen all five image interventions, glyph feedback and matched article outcomes."""

from __future__ import annotations
from collections import defaultdict, Counter
from io import BytesIO
from math import fsum
import sys
from time import perf_counter
from zipfile import ZipFile
from PIL import Image, ImageChops
import numpy as np

from research import grade_stream_image_controls as report
from research import recount_stream_page_language as check
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write

data = report.data
old = data.old
HERE = "research/recount_stream_image_controls.py"
OUT = data.OUT / "verification.json"


def opened(z, key):
    blob = z.read(key)
    assert old.digest(blob) == key
    with Image.open(BytesIO(blob)) as x:
        return x.convert("RGB")


def inspect_sources(roster, history):
    previous, articles, local = data.schedule()
    used = {}
    counts = Counter()
    previous_keys = {a["key"]: a for a in history}
    with ZipFile(old.PHOTOS) as images, ZipFile(data.ROOT / "images.zip") as edited:
        assert set(edited.namelist()) == set(r["image"] for r in roster)
        seen = set()
        for r in roster:
            i, j, name = r["id"], r["number"], r["arm"]
            v = articles[i]
            donor = v["donor"]
            assert r["donor"] == donor and donor != i
            assert v["lang"] == articles[donor]["lang"] == r["lang"]
            base = previous[i, j, "noisy-combined"]
            assert r["earlier"] == base["key"]
            native = previous_keys[base["key"]]
            used[r["key"]] = native["prompt"]["images"][0]["positions"]
            if (i, name) not in seen:
                current = opened(edited, r["image"])
                orig = opened(images, v["camera"]["noisy"]["original"])
                assert current.size == orig.size == tuple(r["size"])
                if name == "blank":
                    assert current.getextrema() == ((255, 255),) * 3
                elif name == "unrelated":
                    sample = opened(images, articles[donor]["camera"]["noisy"]["original"])
                    raster = sample.resize(orig.size, Image.Resampling.LANCZOS)
                    assert ImageChops.difference(current, raster).getbbox() is None
                    assert ImageChops.difference(current, orig).getbbox() is not None
                else:
                    assert r["image"] == v["camera"]["noisy"]["original"]
                seen.add((i, name))
            if name in ("blank", "unrelated"):
                assert r["text"] == base["text"]
            else:
                page = {
                    "exchange": local[donor]["versions"]["learned-line"],
                    "unjoined": v["camera"]["noisy"]["transcript"],
                    "published": v["source"],
                }[name]
                assert old.parallel.reading(page, v["questions"][j], v["lang"]) == r["text"]
            counts[name] += 1
        assert len(seen) == 172 * 5
    return used, counts


def physical(m, questions, replies, length):
    _, native = old.old.lexicon()
    joint = check.Joint(check.Alphabet.qwen(native.alphabet.spelling))
    counts = Counter()
    with ZipFile(report.active.ROOT / "pixels.zip") as z:

        def glyph(key):
            return native.read(check.loads(z.read(key), native)).cells

        for j, (q, a) in enumerate(zip(questions, replies, strict=True)):
            check.check_query(joint.alphabet, glyph(a["source"]), a["prompt"], q)
            assert a["prompt"]["images"][0]["positions"] == length[q["key"]]
            observed, rebuilt = glyph(a["physical"]), glyph(a["wire"])
            delta = check.check_target(joint, observed, rebuilt, a)
            counts.update(steps=len(a["ids"]), raw=len(observed), joined=len(rebuilt), nontrivial=delta)
            if j % 500 == 0:
                print("pixels", j, len(questions), flush=True)
    assert counts["steps"] == m["usage"]["actions"]
    assert len(m["repeated"]) == 10 and all(
        all(r[k] for k in ("feedback", "strokes", "stop", "text")) for r in m["repeated"]
    )
    return dict(counts)


def votes(past, now, result, errors):
    _, articles, _, _, _ = old.old.verify(old.TRANSFER)
    refs = check.other.keyset(articles)
    by = {a["id"]: a for a in articles}
    old_answers = {r["key"]: r for store in (past, now) for r in store[3]}
    ledger = iter(load_rows(report.MARKS, result["score"]))
    present = {}
    for part, panel in ((past, data.HISTORY), (now, data.ARMS)):
        for r in part[1]:
            if r["arm"] not in panel or r["task"] != "read":
                continue
            raw = old_answers[r["key"]]
            req = dict(r, lost=0)
            head, grade = check.other.ballot(req, raw, by[r["id"]], refs)
            v = dict(
                head, **grade, length=len(raw["ids"]), characters=len(raw["text"]), request=r["key"]
            )
            check.difference(v, next(ledger), errors)
            key = (v["lang"], v["arm"], v["unit"], v["number"])
            assert key not in present
            present[key] = v
    assert next(ledger, None) is None and len(present) == 344 * 9 == result["records"]
    return present


def totals(votes, results, drift):
    comparisons = 0
    tests = {}
    for lang, n in (("en", 96), ("zh", 76)):
        order = sorted({key[2] for key in votes if key[0] == lang})
        assert len(order) == n == results[lang]["articles"]
        sample = np.random.default_rng(125398).choice(n, (10000, n))
        count = np.zeros((10000, n), np.int16)
        np.add.at(count, (np.arange(10000)[:, None], sample), 1)
        values = defaultdict(dict)
        for arm in report.TAGS:
            z = [votes[lang, arm, i, j] for i in order for j in range(2)]
            tally = {k: sum(r[k] for r in z) for k in report.baseline.STAT_COUNT}
            for k in ("exact", "f1", "eos", "length", "characters"):
                values[arm][k] = np.asarray(
                    [(x[k] + y[k]) / 2 for x, y in zip(z[::2], z[1::2], strict=True)]
                )
            values[arm]["both"] = (values[arm]["exact"] == 1).astype(float)
            d = dict(
                n=n * 2,
                **tally,
                both=int(values[arm]["both"].sum()),
                **{k: fsum(values[arm][k]) / n for k in ("length", "characters", "f1")},
            )
            check.difference(d, results[lang]["scores"][arm], drift)
        for method in report.TAGS[1:]:
            for name, a in values[report.BASE].items():
                v = a - values[method][name]
                bands = np.percentile((count @ v) / n, [2.5, 97.5])
                measure = dict(delta=fsum(v) / n, gain=int((v > 0).sum()), loss=int((v < 0).sum()))
                target = dict(results[lang]["intact_minus"][method][name])
                low, high = target.pop("interval")
                assert abs(low - bands[0]) < 1e-12 and abs(high - bands[1]) < 1e-12
                check.difference(measure, target, drift)
                comparisons += 1
                if name == "exact" and method in ("blank", "exchange"):
                    tests[lang + "_" + method] = bool(bands[0] > 0)
    return comparisons, tests


def main(pin, score):
    t = perf_counter()
    unit = cpu()
    assert __debug__ and sha(report.OUT) == score and not OUT.exists()
    result = read(report.OUT)
    assert result["freeze"] == pin and all(sha(f) == k for f, k in result["bindings"].items())
    past = data.run.verified(data.PRIOR)
    current = report.active.verify(pin)
    m, r, q, a = current
    locations, roster = inspect_sources(r, past[-1])
    verified = physical(m, q, a, locations)
    drift = []
    grades = votes(past, current, result, drift)
    intervals, criteria = totals(grades, result["results"], drift)
    assert result["checks"] == criteria and result["both_help"] == all(criteria.values())
    record = dict(
        bindings={
            f: sha(f)
            for f in (HERE, check.HERE, report.HERE, "research/audit_stream_reading_transfer.py")
        },
        freeze=pin,
        score=score,
        physical=verified,
        sources=dict(roster),
        records=len(grades),
        intervals=intervals,
        max_drift=max(drift),
        checks=criteria,
        cost=receipt(unit, t),
    )
    write(OUT, record)
    print("verified", sha(OUT), intervals, criteria, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
