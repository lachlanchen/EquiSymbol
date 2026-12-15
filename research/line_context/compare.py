"""Paired estimates for optical breadth and occurrence training, including every failure."""

from collections import defaultdict
import sys
from time import perf_counter

import numpy as np
import rapidfuzz
from research.line_eye import run
from research.line_context import collect, audit, train
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import receipt, cpu

PUBLIC = train.PUBLIC
REPORT = PUBLIC / "result.json"
GRADES = PUBLIC / "grades.jsonl.gz"
METHODS = collect.METHODS
VIEWS = run.VIEWS
SEED = train.SEED
DRAWS = 10000
PREFERENCE = ("context", "print", "rotate", "repeat")
EFFECT = (("print", "repeat"), ("context", "print"), ("context", "rotate"), ("context", "flat"))
CONTRASTS = (*EFFECT, *((k, "predict") for k in PREFERENCE))


def rates(rows):
    if not rows:
        raise ValueError("Empty group")
    prose = rows[0]["cohort"] == "paragraph"
    summaries = {}
    ref = METHODS[0]
    n = sum(r["answers"][ref]["raw_count"] for r in rows)
    nu = sum(r["answers"][ref]["compact_count"] for r in rows)
    assert n >= nu > 0
    out = dict(
        n=len(rows), units=len(set(r["unit"] for r in rows)), size=n, visible_size=nu, methods=summaries
    )
    for k in (
        "typed",
        "previous",
        "previous_title",
        "previous_present",
        "raw",
        "missing",
        "outside",
        "fallback",
    ):
        if k in rows[0]:
            out[k] = sum(x[k] for x in rows)
    for arm in METHODS:
        data = [r["answers"][arm] for r in rows]
        d = dict(
            regions=sum(r["regions"] for r in data),
            failures=sum(r["status"] != "ok" for r in data),
            check=sum(r["fallback"] for r in data),
            changed=sum(r["moved"] for r in data),
        )
        for v in VIEWS:
            r = {k: sum(s[v][k] for s in data) for k in data[0][v]}
            r["cer"] = r["errors"] / n
            r["compact_cer"] = r["compact_errors"] / nu
            if not prose and "previous" not in out:
                r.pop("record")
            d[v] = r
        summaries[arm] = d
    return out


def pairs(rows, a, b, key, view="working", control_view="working"):
    def value(r, k, v):
        return r["answers"][k][v][key] if k in METHODS else r[k]

    delta = [int(value(r, a, view)) - int(value(r, b, control_view)) for r in rows]
    groups = defaultdict(list)
    for r, d in zip(rows, delta, strict=True):
        groups[r["unit"]].append(d)
    d = np.array([np.mean(groups[i]) for i in sorted(groups)], np.float64)
    assert len({len(v) for v in groups.values()}) == 1
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(len(d), size=(DRAWS, len(d)))
    bounds = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    return dict(
        outcome=key,
        first=a,
        second=b,
        view=view,
        control_view=control_view,
        units=len(d),
        observations=len(delta),
        delta=float(d.mean()),
        bounds=bounds.tolist(),
        gain=delta.count(1),
        loss=delta.count(-1),
        same=delta.count(0),
        first_gain=next((r["index"] for r, v in zip(rows, delta, strict=True) if v > 0), None),
        first_loss=next((r["index"] for r, v in zip(rows, delta, strict=True) if v < 0), None),
    )


def compare(rows, goal):
    return dict(summary=rates(rows), paired={a + "-" + b: pairs(rows, a, b, goal) for a, b in CONTRASTS})


def panels(rows, cohort, faces):
    out = {}
    for split in ("dev", "test"):
        for lang in ("en", "zh"):
            q = [r for r in rows if (r["cohort"], r["split"], r["language"]) == (cohort, split, lang)]
            assert len(q) == 512 and sorted({r["unit"] % 256 for r in q}) == list(range(256))
            base = split + "_" + lang
            for key in faces:
                use = [r for r in q if r["face"] == key]
                assert len(use) == len({r["unit"] for r in use}) == 256
                out[base + "_" + key] = compare(use, "title")
            out[base] = compare(q, "title")
    return out


def cell(group, m, goal="title"):
    return group["summary"]["methods"][m]["working"][goal]


def certify(old, first, second, prose, arm):
    # Compare integer counts directly so touching a margin cannot turn into a rounding win.
    old_ming = first["test_en_ming"]
    pair = old_ming["paired"][arm + "-predict"]
    assert cell(old_ming, "predict") == 109
    conditions = {
        "gain40": pair["gain"] - pair["loss"] >= 40,
        "gain_lower": pair["bounds"][0] > 0,
        "prose": 10000
        * (
            prose["methods"][arm]["working"]["compact_errors"]
            - prose["methods"]["predict"]["working"]["compact_errors"]
        )
        <= 30 * prose["visible_size"],
    }
    for prefix, study in (("second", second), ("browser", first), ("earlier", old)):
        for k, d in study.items():
            if study is not old and (not k.startswith("test_") or k.count("_") != 2):
                continue
            goal = "record" if study is old else "title"
            n = d["summary"]["n"]
            key = prefix + "_" + k
            now = cell(d, arm, goal)
            conditions[key + "_level"] = now * 4 >= 3 * n
            if study is old or (study is first and k != "test_en_ming"):
                conditions[key + "_retained"] = 100 * (now - cell(d, "predict", goal)) >= -2 * n
    assert len(conditions) == 22
    return dict(conditions=conditions, qualified=all(conditions.values()))


def gate(old, first, second, prose):
    qualified = {arm: certify(old, first, second, prose, arm) for arm in PREFERENCE}
    pick = next((m for m, x in qualified.items() if x["qualified"]), None)

    def both(k, threshold=0):
        return all(second["test_" + lang]["paired"][k]["bounds"][0] > threshold for lang in ("en", "zh"))

    effects = dict(
        breadth=both("print-repeat"),
        occurrence=both("context-print") and both("context-rotate"),
        within_two=both("context-flat", -0.02),
    )
    return dict(assessed=qualified, eligible=pick, effects=effects)


def aggregate(rows):
    assert len(rows) == collect.COUNT
    screen = {}
    for lang in ("en", "zh"):
        for face in ("sans", "serif"):
            local = [
                x for x in rows if (x["cohort"], x["language"], x["face"]) == ("earlier", lang, face)
            ]
            assert len(local) == 512 and len({x["unit"] for x in local}) == 256
            screen[lang + "_" + face] = compare(local, "record")
    browser = panels(rows, "browser", ("regular", "ming"))
    other = panels(rows, collect.MORE, tuple(collect.data.FONTS))
    para = [r for r in rows if r["cohort"] == "paragraph"]
    prose = rates(para)
    assert prose["n"] == 624 and prose["visible_size"] == 222208
    return dict(
        earlier=screen,
        browser=browser,
        second=other,
        paragraph=prose,
        by_face={k: rates([r for r in para if r["face"] == k]) for k in ("sans", "serif")},
        decisions=gate(screen, browser, other, prose),
    )


def main(pin, typing):
    t = perf_counter()
    group = cpu()
    if REPORT.exists() or GRADES.exists():
        raise FileExistsError("Keep the first set of grades")
    fingerprint = sha(audit.__file__)
    digest = save_rows(GRADES, audit.grade(pin, typing))
    data = list(load_rows(GRADES, digest))
    result = aggregate(data)
    cost = receipt(group, t)
    assert sha(audit.__file__) == fingerprint and cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REPORT,
        dict(
            plan=train.PLAN,
            freeze=pin,
            control=typing,
            prior=audit.PRIOR,
            code=sha(__file__),
            audit=fingerprint,
            measures=sha(audit.measures.__file__),
            grades=digest,
            seed=SEED,
            draws=DRAWS,
            rapidfuzz=rapidfuzz.__version__,
            cost=cost,
            **result,
        ),
    )
    print(sha(REPORT), result["decisions"]["effects"], result["decisions"]["eligible"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
