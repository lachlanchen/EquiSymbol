"""Measure the submitted answer and the availability of its wording separately."""

from collections import Counter
from itertools import chain
import json
from statistics import median
import sys
import numpy as np
from zipfile import ZipFile
from research.reading_volume.grade import (
    score,
    original,
    locate,
    observed,
    units,
    PROPERTIES,
)
from . import emit as e, join, study as s
from .study import c

LOG = "scores.jsonl.gz"
ACTIONS = (*e.MODES, "exchange", "swapped")
DRAWS = 10000
DIFF = (
    ("uniform", "match"),
    ("uniform", "first"),
    ("uniform", "exchange"),
    ("sweep", "swapped"),
    ("sweep", "uniform"),
    ("three", "uniform"),
    ("one", "match"),
    ("three", "match"),
)


def references(closure, lang):
    assert closure["verified"] and len(closure["audits"]) == 2
    with ZipFile(c.check(e.reserve.source.FILE, e.reserve.source.SHA)) as z:
        rows = map(json.loads, z.read(e.reserve.name(lang)).splitlines())
        return list(rows)


def outcomes(closure, arm, lang):
    name = arm + "-" + lang
    model = s.read(name, closure["releases"][name])
    _, articles, layout = e.open_inputs(closure["roster"], lang)
    refs = references(closure, lang)
    answer = {}
    groups = []
    clocks = Counter()
    measure = []
    with ZipFile(s.file(model, name + ".zip")) as zipfile:
        for i, (doc, plan, run) in enumerate(
            zip(articles, layout, s.rows(model, name + ".jsonl.gz"), strict=True)
        ):
            assert run["key"] == doc["key"] == plan["key"] and run["index"] == i
            matched = any(any(stats.values()) for stats in doc["flags"].values())
            matched |= any(any(q["matches"].values()) for q in doc["questions"])
            clocks.update(
                dict(
                    opening=run["opened"],
                    transport=run["transport"],
                    sheets=run["inputs"],
                    missing=len(run["missing"]),
                )
            )
            fields = [p["index"] for p in run["pages"]]
            sheets = [observed(p["marks"], zipfile, lang) for p in run["pages"]]
            groups.append(
                dict(
                    article=i,
                    key=run["key"],
                    arm=arm,
                    lang=lang,
                    clean=not matched,
                    ids=[],
                )
            )
            for n, q in enumerate(run["records"]):
                loc = q["position"]
                labels = refs[loc]
                assert (
                    labels["_id"] == q["id"]
                    and c.digest(labels["input"]) == q["question"]
                )
                strings = labels["answers"]
                assert isinstance(strings, list) and all(
                    isinstance(r, str) for r in strings
                )
                terms = [u for r in strings if (u := units(r, lang))]
                pages = [
                    j
                    for j, stream in zip(fields, sheets, strict=True)
                    if locate(stream, terms)
                ]
                row = answer.setdefault(loc, dict(position=loc, answers={}))
                if q["other"]:
                    run_modes = ("exchange", "swapped")
                else:
                    assert c.digest(labels["context"]) == run["key"]
                    groups[-1]["ids"].append(loc)
                    row.update(original(doc, plan["fields"], terms))
                    row.update(
                        available=bool(terms), references=len(strings), evidence=pages
                    )
                    run_modes = e.MODES
                    if "times" in q["report"]:
                        clocks.update(q["report"]["times"])
                        if n == 0 and i < 12:
                            times = q["report"]["timed"]
                            assert min(times.values()) > 0
                            measure.append(
                                dict(
                                    article=i,
                                    read=times,
                                    windows={
                                        method: q["answers"][method]["windows"]
                                        for method in times
                                    },
                                )
                            )
                for mode in run_modes:
                    assert mode not in row["answers"]
                    row["answers"][mode] = score(
                        q,
                        fields,
                        dict(terms=terms, pages=pages),
                        {"exchange": "uniform", "swapped": "sweep"}.get(mode, mode),
                        lang,
                    )
    assert set(answer) == set(range(len(refs)))
    for item in answer.values():
        assert set(item["answers"]) == set(ACTIONS)
    for group in groups:
        group["rows"] = [answer[j] for j in group.pop("ids")]
        assert group["rows"]
    timing = dict(measured=len(measure), clock=dict(clocks), first=measure)
    for method in ("uniform", "match"):
        d = [p["read"][method] for p in measure]
        timing[method] = dict(
            total=sum(d),
            median=median(d) if d else None,
            windows=sum(p["windows"][method] for p in measure),
        )
    return groups, timing


def matrix(groups):
    return np.asarray(
        [
            np.mean(
                [
                    [
                        [row["answers"][method][k] for k in PROPERTIES]
                        for method in ACTIONS
                    ]
                    for row in d["rows"]
                ],
                axis=0,
            )
            for d in groups
        ]
    )


def descriptor(groups):
    questions = list(chain.from_iterable(g["rows"] for g in groups))
    answers = [r["answers"]["uniform"] for r in questions]
    statistics = dict(
        articles=len(groups),
        questions=len(questions),
        with_keys=sum(q["available"] for q in questions),
        clean=sum(g["clean"] for g in groups),
        original=sum(q["whole"] for q in questions),
        crossing=sum(bool(q["crosses"]) for q in questions),
        uncertain_crossing=sum(q["crosses"] is None for q in questions),
        individual_sheet=sum(bool(q["on_original"]) for q in questions),
        readable=sum(bool(q["evidence"]) for q in questions),
        rank=Counter(
            "no_question" if q["rank"] is None else str(q["rank"])
            for q in answers
            if q["found"]
        ),
        original_without_reading=sum(
            q["whole"] and not q["evidence"] for q in questions
        ),
        reading_without_original=sum(
            not q["whole"] and bool(q["evidence"]) for q in questions
        ),
    )
    record = {}
    base = matrix(groups).mean(0)
    for i, method in enumerate(ACTIONS):
        outputs = [r["answers"][method] for r in questions]
        totals = {k: sum(x[k] for x in outputs) for k in PROPERTIES}
        probabilities = [x["probability"] for x in outputs if x["delivered"]]
        record[method] = dict(
            total=totals,
            raw={k: v / len(questions) for k, v in totals.items()},
            articles=dict(zip(PROPERTIES, base[i].tolist())),
            all_exact=sum(
                all(row["answers"][method]["exact"] for row in g["rows"])
                for g in groups
            ),
            first_miss=next((x["category"] for x in outputs if not x["exact"]), None),
            types=Counter(x["category"] for x in outputs),
            quoted_exact=sum(x["quoted"] and x["exact"] for x in outputs),
            probability=None
            if not probabilities
            else sum(probabilities) / len(probabilities),
        )
    return statistics | dict(modes=record)


def contrasts(parts):
    # Use identical article draws for every arm and every reported variable.
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    samples = {}
    for lang in s.LANG:
        v = matrix(parts[lang])
        n = len(v)
        ids = rng.integers(n, size=(DRAWS, n))
        w = np.zeros((DRAWS, n))
        np.add.at(w, (np.arange(DRAWS)[:, None], ids), 1 / n)
        samples[lang] = np.concatenate(
            (
                v.mean(0, keepdims=True),
                (w @ v.reshape((n, -1))).reshape((DRAWS, len(ACTIONS), -1)),
            )
        )
    samples["equal"] = (samples["en"] + samples["zh"]) / 2
    ret = {}
    for lang, data in samples.items():
        diffs = {}
        for a, b in DIFF:
            values = data[:, ACTIONS.index(a)] - data[:, ACTIONS.index(b)]
            limits = np.quantile(values[1:], [0.025, 0.975], axis=0, method="linear")
            diffs[a + "-" + b] = {
                k: dict(
                    point=float(values[0, i]),
                    low=float(limits[0, i]),
                    high=float(limits[1, i]),
                )
                for i, k in enumerate(PROPERTIES)
            }
        ret[lang] = diffs
    return ret


def decision(summary, pairs, times):
    tests = {
        k: pairs["equal"]["uniform-" + k]["f1"]["low"] > 0 for k in ["match", "first"]
    }
    for lang, record in summary.items():
        tests[lang + "-exchange"] = pairs[lang]["uniform-exchange"]["f1"]["low"] > 0
        tests[lang + "-match"] = pairs[lang]["uniform-match"]["f1"]["point"] >= 0
        tests[lang + "-coverage"] = (
            record["modes"]["uniform"]["total"]["delivered"]
            >= 0.95 * record["questions"]
        )
    return dict(tests=tests, eligible=all(tests.values()))


def report(allrows, timing):
    result = {}
    for arm, items in allrows.items():
        summaries = {lang: descriptor(group) for lang, group in items.items()}
        clean = {
            lang: [d for d in group if d["clean"]] for lang, group in items.items()
        }
        paired = contrasts(items)
        sens = (
            None
            if not all(clean.values())
            else dict(
                summary={k: descriptor(v) for k, v in clean.items()},
                paired=contrasts(clean),
            )
        )
        result[arm] = dict(
            summary=summaries,
            paired=paired,
            screened=sens,
            decision=decision(summaries, paired, timing[arm]),
        )
    return result


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "reserve.py",
        s.R / "join.py",
        c.check(s.path("closure"), pin),
        c.check(e.reserve.source.FILE, e.reserve.source.SHA),
    )
    closure = join.joined(pin)
    allrows, timing = {}, {}
    for arm in s.ARMS:
        allrows[arm], timing[arm] = {}, {}
        for lang in s.LANG:
            docs, clocks = outcomes(closure, arm, lang)
            allrows[arm][lang] = docs
            timing[arm][lang] = clocks
            print(arm, lang, len(docs), flush=True)
    result = report(allrows, timing)
    files = {
        LOG: c.rows(
            s.W / LOG,
            (doc for group in allrows.values() for g in group.values() for doc in g),
        )
    }
    assert sum(f.stat().st_size for f in s.W.glob("*")) < 9 << 30
    s.finish(
        "result",
        t,
        b,
        closure=pin,
        files=files,
        timing=timing,
        assessments=result,
        primary="pair",
        decisions={name: review["decision"] for name, review in result.items()},
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(sys.argv[1])
