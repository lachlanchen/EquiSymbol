"""Position, spelling, joint decisions and shifts relative to the public model."""

from collections import Counter
from statistics import mean
import sys
from zipfile import ZipFile
import numpy as np

from equisymbol.paired_stream import PairedStrip
from research.number_binding import study as ny, panel as preparation, score as counting
from research.open_reading import grade, emit, reserve as r, study as base
from . import transfer, study as s
from .study import c

BOTH = ("two", "four")
TESTS = (
    ("paired", "four", "two"),
    ("matched", "four", "twin"),
    ("retrain", "twin", "two"),
)


def contrast(points, groups):
    """Item-weighted differences, resampling whole title groups."""
    assert len(points) == len(groups) > 0
    x = np.asarray(points, dtype="f8")
    _, index = np.unique(groups, return_inverse=True)
    n = np.bincount(index)
    v = np.bincount(index, weights=x)
    trials = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        len(n), size=(10000, len(n))
    )
    lo, hi = np.quantile(v[trials].sum(1) / n[trials].sum(1), [0.025, 0.975])
    return dict(
        groups=len(n),
        items=len(x),
        gains=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        delta=float(x.mean()),
        lower=float(lo),
        upper=float(hi),
    )


def decisions(rows):
    assert rows and len({x["title"] for x in rows}) == len(rows)
    arms = transfer.ARMS if "twin" in rows[0] else BOTH
    assert all(("twin" in x) == ("twin" in arms) for x in rows)
    counts = {a: {k: sum(r[a][k] for r in rows) for k in rows[0][a]} for a in arms}
    effects = {
        tag: {
            k: contrast([r[a][k] - r[b][k] for r in rows], [r["title"] for r in rows])
            for k in ("both", "digit_pair", "all_four")
        }
        for tag, a, b in TESTS
        if a in arms and b in arms
    }
    return dict(n=len(rows), counts=counts, **effects)


def physical(record, z, sheets):
    if not record.get("packet"):
        assert record["error"]
        return False
    pair = PairedStrip.loads(transfer.get(z, record["packet"]))
    src = PairedStrip.loads(transfer.get(sheets, record["p"]))
    q = PairedStrip.loads(transfer.get(sheets, record["q"]))
    doc = record["detail"]
    lo, u = doc["bounds"]
    assert len(q) == doc["question"]["count"]
    assert 0 <= lo < u <= len(src) == doc["page"]["count"]
    assert len(pair) == u - lo == doc["count"] <= 96
    assert (
        pair == src.select(lo, u)
        and pair.original.fingerprint == doc["original"]["sha256"]
        and pair.reading.fingerprint == doc["proposed"]["sha256"]
    )
    assert doc["eqr_sha256"] == record["packet"]
    assert record["answer"] == doc["page"]["text"][lo:u] == doc["text"]
    return True


def numbers(applied, ny_score):
    old = c.read(ny.A / "score.json", ny_score)
    assert old["verified"] and old["emit"] == applied["quantities"]
    c.verify(old["bindings"])
    issued, raw = transfer.data(old["emit"])
    table = c.read(ny.A / "panel.json", issued["panel"])
    rows = list(c.consume(ny.W / ny.PANEL, table["files"][ny.PANEL]))
    jobs, keys, _ = preparation.requests(rows)
    assert c.digest(preparation.encoded(keys)) == table["manifest"]
    seen = set()
    focus = {}
    details = Counter()
    with ZipFile(raw) as sheets, ZipFile(s.file(applied, transfer.INK)) as answers:
        assert sheets.read("jobs.jsonl") == preparation.encoded(jobs)
        previous = list(c.consume(ny.W / ny.RECORDS, issued["files"][ny.RECORDS]))
        original = list(transfer.inputs(issued, sheets))
        for rec, (arm, line, p, q) in zip(
            s.rows(applied, transfer.LOG),
            [(a, *x) for a in transfer.ARMS for x in original],
            strict=True,
        ):
            assert (rec["arm"], rec["line"], rec["p"], rec["q"]) == (arm, line, p, q)
            ok = physical(rec, answers, sheets)
            key = keys[line - 1]
            assert key["mode"] == "quick"
            if not ok:
                details[arm + "_missing"] += 1
            else:
                seen.add(rec["packet"] + ".eqr")
                details[arm + "_verified"] += 1
            if arm == "two":
                was = previous[line - 1]
                actual = was["output"]
                layer = was["streams"].get("answer")
                prior = bool(actual["complete"] and layer)
                equal = ok == prior and rec.get("answer", "") == actual.get("text", "")
                details["same_text_stop"] += int(equal)
                details["same_bytes"] += int(equal and layer == rec.get("packet"))
                if ok and prior:
                    equal = equal and PairedStrip.loads(
                        transfer.get(sheets, layer)
                    ) == PairedStrip.loads(transfer.get(answers, rec["packet"]))
                details["same_both"] += int(equal)
            label = (key["k"], key["form"], key["q"], arm)
            assert label not in focus
            focus[label] = dict(
                ok=ok, answer=rec.get("answer", ""), error="error" in rec
            )
        assert len(seen) == len(answers.namelist()) and seen == set(answers.namelist())
    assert len(focus) == applied["requests"] == 250 * len(transfer.ARMS)
    pages = [
        dict(
            title=r["title"],
            lang=r["lang"],
            **{arm: counting.check(r, focus, arm, k) for arm in transfer.ARMS},
        )
        for k, r in enumerate(rows)
    ]
    scores = {lg: decisions([r for r in pages if r["lang"] == lg]) for lg in base.LANG}
    if details["same_both"] == 250:
        for lg, x in scores.items():
            for field, count in x["counts"]["two"].items():
                if field not in ("refused", "errors"):
                    assert old["totals"][lg]["counts"]["quick"][field] == count
    cases = {}
    for (which, name, k, arm), r0 in focus.items():
        if which != -1:
            continue
        v = r0["answer"]
        cases.setdefault(arm, []).append(
            dict(
                view=name,
                phase=k + 1,
                hit=r0["ok"] and counting.correct(v, k + 1, name),
                number=v if v in ("24", "96", "24 GPUs", "96 GPUs") else None,
                sha=c.digest(v),
            )
        )
    assert all(len(v) == 10 for v in cases.values())
    return dict(articles=scores, replay=details, captions=cases), pages


def retention(trial, twin):
    original = base.read("outputs", s.ANSWERS)
    totals = base.read("score", s.SCORE)
    assert totals["outputs"] == s.ANSWERS and original["export"] == s.OLD
    model = base.read("export", s.OLD)
    panel, rows, pages = emit.plan(model)
    names = [emit.address(p, i, m) for p in rows for m in base.FORMS for i in (0, 1)]
    assert (
        len(names) == 1536
        and original["engine"] == trial["engine"] == twin["engine"]
        and trial["reservation"] == original["reservation"] == twin["reservation"]
    )
    logs = {}
    checks = {}
    for tag, root, d in (
        ("two", base, original),
        ("twin", s, twin),
        ("four", s, trial),
    ):
        table = {}
        with ZipFile(base.file(panel, r.PAGES)) as images, ZipFile(
            root.file(d, emit.INK if tag == "two" else d["ink"])
        ) as packets:
            inspector = grade.Ink(panel, images, packets)
            marks = 0
            for rec, key in zip(
                root.rows(d, emit.LOG if tag == "two" else d["log"]), names, strict=True
            ):
                assert all(v == rec[k] for k, v in key.items())
                pid, side, arm = key["pid"], key["side"], key["arm"]
                count, _ = inspector.check(
                    rec, pages[key["seen"]], pages[pid]["items"][side]
                )
                marks += count
                if tag != "two":
                    other = logs["two"][pid, side, arm]
                    assert all(rec[k] == other[k] for k in ("inputs", "p", "q"))
                table[pid, side, arm] = rec
            assert len(inspector.checked) == len(packets.namelist()) == d["packets"]
            assert len(table) == 1536 and inspector.figures == d["counts"]["chosen"]
            checks[tag] = dict(
                answers=inspector.figures, marks=marks, distinct=len(inspector.checked)
            )
            inspector.image.cache_clear()
        logs[tag] = table
    assert totals["verified_answer_cells"] == checks["two"]["marks"]
    data = []
    for p, ref in zip(rows, base.rows(panel, r.REFERENCES), strict=True):
        assert all(p[k] == ref[k] for k in ("group", "pid", "lang", "donor"))
        for cond in grade.CONDITIONS:
            row = dict(lang=p["lang"], pid=p["pid"], group=p["group"], condition=cond)
            for tag, table in logs.items():
                scores = []
                for i, (query, label) in enumerate(
                    zip(p["items"], ref["values"], strict=True)
                ):
                    assert query["id"] == label["id"]
                    answer = (
                        table[p["pid"], 1 - i, "print"]
                        if cond == "companion"
                        else table[p["pid"], i, cond]
                    )
                    scores.append(
                        grade.judge(answer.get("answer"), label["gold"], p["lang"])
                    )
                row[tag] = dict(
                    exact=sum(a["exact"] for a in scores),
                    both=int(all(a["exact"] for a in scores)),
                    f1=mean(a["f1"] for a in scores),
                )
            data.append(row)
    results = {}
    for lang in base.LANG:
        results[lang] = {}
        for cond in grade.CONDITIONS:
            sel = [x for x in data if x["condition"] == cond and x["lang"] == lang]
            assert len(sel) == 128
            local = {}
            for tag in transfer.ARMS:
                local[tag] = dict(
                    exact=sum(x[tag]["exact"] for x in sel),
                    both=sum(x[tag]["both"] for x in sel),
                    f1=mean(x[tag]["f1"] for x in sel),
                )
            reference = totals["estimates"][lang]["arms"][cond]
            for key, value in local["two"].items():
                assert abs(value - reference[key]) < 1e-10
            for label, a, b in TESTS:
                local["comparisons" if label == "paired" else label] = {
                    key: contrast(
                        [
                            (d[a][key] - d[b][key]) / (2 if key == "exact" else 1)
                            for d in sel
                        ],
                        [v["group"] for v in sel],
                    )
                    for key in ("exact", "both", "f1")
                }
            results[lang][cond] = local
    return dict(splits=results, physical=checks), data


def decision(q, keep, *, matched=False):
    label, prior, ref = (
        ("matched", "matched", "twin") if matched else ("paired", "comparisons", "two")
    )
    return dict(
        improved=all(x[label]["both"]["lower"] > 0 for x in q["articles"].values()),
        retained=all(
            v[k][prior]["exact"]["delta"] >= -0.02
            for v in keep["splits"].values()
            for k in ("print", "typed")
        ),
        replayed=q["replay"]["same_both"] == 250,
        complete=all(
            q["replay"].get(a + "_verified", 0) == 250
            and keep["physical"][a]["answers"] == 1536
            for a in (ref, "four")
        ),
    )


def main(quantities, ordinary, repeated, other):
    t, b = s.begin(
        "score",
        s.R / "score.py",
        s.R / "transfer.py",
        s.R / "reading.py",
        s.path("transfer"),
        s.path("reading"),
        s.path("reread"),
        s.path("repack"),
        s.path("pack"),
        base.R / "grade.py",
        base.R / "reserve.py",
        c.check(base.path("score"), s.SCORE),
        c.check(base.path("outputs"), s.ANSWERS),
        "research/number_binding/panel.py",
        "research/number_binding/score.py",
        "research/paper_caption/read.py",
        c.check(ny.A / "score.json", other),
        "equisymbol/paired_stream.py",
        "tests/test_row_assessment.py",
    )
    q = s.follow("transfer", quantities)
    p = s.follow("reading", ordinary)
    twin = s.follow("reread", repeated)
    assert q["repack"] == twin["export"] and q["pack"] == p["export"]
    control = s.follow("repack", q["repack"])
    assert twin["sha"] == control["model"]["sha"]
    model = s.follow("pack", q["pack"])
    assert p["sha"] == model["model"]["sha"]
    typed, papers = numbers(q, other)
    assert model["start"] == control["start"]
    kept, pages = retention(p, twin)
    gate = decision(typed, kept)
    matched = decision(typed, kept, matched=True)
    files = {
        "quantity.gz": c.rows(s.W / "quantity.gz", papers),
        "retention.gz": c.rows(s.W / "retention.gz", pages),
    }
    print(typed["articles"], kept["physical"], gate, flush=True)
    s.finish(
        "score",
        t,
        b,
        transfer=quantities,
        reading=ordinary,
        reread=repeated,
        initial=model["start"],
        prior=other,
        files=files,
        seed=s.SEED,
        numbers=typed,
        ordinary=kept,
        criteria=gate,
        matched=matched,
        eligible=all(gate.values()) and all(matched.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
