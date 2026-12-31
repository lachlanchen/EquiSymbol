"""Independent scalar path from raw optical runs and released weights to policy counts."""

from __future__ import annotations
from collections import defaultdict
from math import exp, log, log1p, fsum
from statistics import fmean
import sys
import numpy as np

from research.document_reading import inference as orig, assess, enroll
from research.page_memory import documents
from research.one_field import warm
from research.stream_exam_kit import load_rows
from . import study as s


def spell(text, refs):
    guess = " ".join(text.lower().split())
    return int(bool(guess) and any(guess == " ".join(r.lower().split()) for r in refs))


def unpack(raw):
    words = [[] for _ in raw["boxes"]]
    for (parent, a, b, key), confidence in zip(
        raw["runs"], raw["probabilities"], strict=True
    ):
        assert a < b and key >= 1
        words[parent].append(float(np.float32(confidence)))
    marks = []
    ids = []
    undefined = []
    for j, seq in enumerate(words):
        if j:
            ids.append(-1)
            marks.append(None)
        if not seq:
            undefined.append(len(ids))
        for value in seq or [0.0]:
            ids.append(j)
            marks.append(value)
    scores = list(map(float, np.asarray(raw["scores"], dtype=np.float32)))
    return ids, marks, scores, raw["lines"], undefined


def three(seq):
    if not seq:
        return [0.0, 0.0, 0.0]
    return [min(seq), fmean(seq), log1p(fsum(-log(max(1e-6, a)) for a in seq))]


def features(original, page):
    if original["camera"] != "scan" or original["status"] != "ok":
        return None
    ids, marks, scores, lines, undefined = page
    begin, end = original["start"], original["end"]
    ix = ids[begin:end]
    assert ix == original["word"]
    unknown = [i - begin for i in undefined if begin <= i < end]
    assert unknown == original["unknown"]
    z = {i for i in ix if i >= 0}
    values = [a for a in marks[begin:end] if a is not None]
    detector = [scores[i] for i in z]
    cuts = any(0 < j < len(ids) and ids[j] == ids[j - 1] >= 0 for j in (begin, end))
    p = original["probability"]
    c = max(1e-6, min(p, 0.999999))
    first = [
        p,
        log(c),
        log(1.0 - c),
        log(len(ids)),
        log(len(ix)),
        log(1 + len(z)),
        int(len({lines[t] for t in z}) > 1),
        int(cuts),
        int(min(ix[0], ix[-1]) < 0),
    ]
    second = [
        *three(values),
        *three(detector),
        len(unknown) / max(1, len(values)),
        fmean(a for a in marks if a is not None),
        fmean(scores),
    ]
    return first + second


def predict(model, v):
    if v is None:
        return 0.0
    n = len(model["center"])
    features = (
        min(8.0, max(-8.0, (a - b) / c))
        for a, b, c in zip(v[:n], model["center"], model["scale"], strict=True)
    )
    x = model["weights"]
    score = x[0] + fsum(w * f for w, f in zip(x[1:], features, strict=True))
    return 1.0 / (1.0 + exp(-score))


def compare(p, v, models):
    q = {"mass": v[0] if v else 0.0, **{k: predict(m, v) for k, m in models.items()}}
    for key, value in q.items():
        for cut in (0.5, 0.8, 0.9):
            assert (value >= cut) == (p[key] >= cut)
    delta = max(abs(v - p[k]) for k, v in q.items())
    assert delta < 1e-10
    return delta


def interval_check(keys, estimates):
    labels = sorted(set(keys))
    grouped = defaultdict(list)
    for i, key in enumerate(keys):
        grouped[key].append(i)
    cols = np.asarray(
        [
            [fsum(x[i] for i in grouped[key]) for x in estimates.values()]
            for key in labels
        ]
    )
    rng = np.random.default_rng(20270102)
    # Directly repeat selected groups. Avoid the original multiplicity projection.
    return np.stack(
        [
            cols[indices].sum(axis=0)
            for indices in rng.integers(0, len(labels), size=(10_000, len(labels)))
        ]
    )


def check_bounds(point, numerator, denominator):
    a = numerator / denominator
    ci = np.percentile(a, [2.5, 97.5])
    err = float(abs(ci - np.asarray(point["ci"])).max())
    assert err < 1e-10
    return err


def report(subset, out):
    y = [x["hit"] for x in subset]
    keys = [x["document"] for x in subset]
    assert (
        sum(y) == out["exact"]
        and len(keys) == out["requests"]
        and len(set(keys)) == out["documents"]
    )
    estim = out["estimates"]
    scores = {}
    u = {}
    for k in ("mass", "site", "ink"):
        v = [x["values"][k] for x in subset]
        scores[k] = [(a - b) ** 2 for a, b in zip(v, y)]
        assert abs(fmean(scores[k]) - estim["loss." + k]["mean"]) < 1e-12
        retained = [i for i, x in enumerate(subset) if x["usable"]]
        assert (
            abs(fmean(scores[k][i] for i in retained) - estim["scanloss." + k]["mean"])
            < 1e-12
        )
        top = sorted(retained, key=lambda i: (-v[i], subset[i]["index"]))[
            : len(keys) // 5
        ]
        for cut in (0.5, 0.8, 0.9, "fifth"):
            which = top if cut == "fifth" else [i for i in retained if v[i] >= cut]
            hits = sum(y[j] for j in which)
            q = out["policies"][k + "." + str(cut)]
            assert q == dict(
                offered=len(which),
                reviewed=len(keys) - len(which),
                correct=hits,
                wrong=len(which) - hits,
                points=hits * 5 - len(which) * 4,
            )
        u[k] = [(5 * h - 4) if p >= 0.8 else 0 for p, h in zip(v, y)]
    terms = out["alignment"]
    assert (
        abs(
            terms["squared_move"]
            - fmean((x["values"]["ink"] - x["values"]["site"]) ** 2 for x in subset)
        )
        < 1e-12
    )
    assert (
        abs(
            terms["double_covariation"]
            - terms["squared_move"]
            - estim["loss.site-ink"]["mean"]
        )
        < 1e-12
    )
    inputs = dict(
        n=[1] * len(keys),
        gain=[a - b for a, b in zip(scores["site"], scores["ink"])],
        points=u["ink"],
        diff=[a - b for a, b in zip(u["ink"], u["site"])],
    )
    raw = interval_check(keys, inputs).T
    names = ("loss.site-ink", "utility.ink.0.8", "utility.ink-site.0.8")
    return [
        check_bounds(estim[k], v, raw[0]) for k, v in zip(names, raw[1:], strict=True)
    ]


def check_times(calls, timed, rows, refs, meta):
    replies = list(load_rows(warm.LEDGER, meta["answers"]))
    assert len(calls) == len(timed) == 768 and len(replies) == 1024
    for j, (c, q) in enumerate(zip(calls, replies[256:], strict=True)):
        i = c["index"]
        w = rows[i]
        a = spell(c["reply"]["text"], refs[i])
        b = spell(q["text"], refs[i]) if q["stop"] == "eos" else 0
        k = j // 256
        v = timed[j]
        assert (c["sweep"], q["pass"], v["sweep"], v["timing"], v["index"]) == (
            k,
            k + 1,
            k,
            j % 256,
            i,
        )
        trial = w["repeats"][k]
        offer = trial["values"]["ink"] >= 0.8
        assert (a, b, offer, c["ns"], q["ns"]) == (
            v["native"],
            v["large"],
            v["offered"],
            v["native_ns"],
            v["large_ns"],
        )
        assert v["composed"] == (a if offer else b)
        assert v["composed_ns"] == c["ns"] + q["ns"] * (1 - offer)
        assert v["additional_ns"] == trial["ns"] + w["observations_ns"]
    group = [v["document"] for v in timed]
    x = dict(
        n=[1] * 768,
        hits=[v["composed"] - v["large"] for v in timed],
        saving=[(v["large_ns"] - v["composed_ns"]) * 1.0e-6 for v in timed],
    )
    return interval_check(group, x).T


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        documents.OUT,
        orig.ALL,
        warm.OUT,
        "research/document_reading/assess.py",
        "research/stream_exam_kit.py",
    )
    z = s.read("result", pin)
    closure = s.read("score", z["score"])
    state = s.read("fit", closure["fit"])
    assert z["grades"] == s.GRADE and closure["reader"] == s.PAGE
    models = s.c.read(s.LOCAL / "confidence.json", state["files"]["confidence.json"])[
        "models"
    ]
    rows = list(s.rows(closure, s.LOCAL / "scores.gz"))
    native = s.c.read(documents.OUT, s.READ)
    stock = s.c.read(orig.ALL, s.CAMERAS)
    photos = {
        x["page"]: unpack(x["observations"]) if x["observations"] else None
        for x in load_rows(orig.PAGES, stock["files"][orig.PAGES.name])
    }
    assert len(photos) == 1286
    inputs = enroll.verify(s.VAL)
    refs = assess.official(native["bindings"]["prior"])
    answers = load_rows(documents.ANSWERS, native["files"][documents.ANSWERS.name])
    maximum = 0.0
    for i, (x, r, q, g) in enumerate(zip(rows, answers, inputs, refs, strict=True)):
        assert (
            x["index"] == i == r["index"]
            and x["page"] == q["page"]
            and x["document"] == q["document"]
        )
        assert x["clean"] == q["clean"]
        reply = r["outputs"]["page"]["auto"]
        x["hit"] = spell(reply["text"], g)
        v = features(reply, photos[q["page"]])
        x["usable"] = v is not None
        maximum = max(maximum, compare(x["values"], v, models))
    bounds = []
    for subset, data in (
        (rows, z["full"]),
        ([r for r in rows if r["clean"]], z["disjoint"]),
    ):
        bounds.extend(report(subset, data))
    calls = list(load_rows(documents.CLOCK, native["files"][documents.CLOCK.name]))
    for j, x in enumerate(calls):
        r = rows[x["index"]]
        v = features(x["reply"], photos[r["page"]])
        maximum = max(maximum, compare(r["repeats"][j // 256]["values"], v, models))
    timed = list(s.rows(z, s.LOCAL / "accounting.gz"))
    n, h, ms = check_times(calls, timed, rows, refs, s.c.read(warm.OUT, s.WARM))
    effects = z["accounting"]["effects"]
    bounds.extend(
        [
            check_bounds(effects["exact_change"], h, n),
            check_bounds(effects["ms_saved"], ms, n),
        ]
    )
    s.end(
        "check",
        t,
        b,
        result=pin,
        original=len(rows),
        timed=len(calls),
        max_probability_error=maximum,
        intervals=len(bounds),
        max_quantile_error=max(bounds),
        outcomes="exact on original spellings",
        policies=24,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
