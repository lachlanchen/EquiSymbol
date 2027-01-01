"""Read answers only after image and reentry checks have closed."""

from collections import Counter
import sys
import numpy as np
from research.open_reading.corpus import normalized as normalize
from . import study as s, reserve as r, emit
from .study import c

SCORES = "scores.jsonl.gz"
DRAWS = 10_000


def f1(seq, expected):
    if not seq or not expected:
        return 0.0
    hits = sum((Counter(seq) & Counter(expected)).values())
    return 2.0 * hits / (len(seq) + len(expected))


def measure(row, answers, lang="zh"):
    value = normalize(row["text"], lang) if row["complete"] else ""
    refs = [normalize(y, lang) for y in answers]
    return dict(
        exact=int(bool(value) and value in refs),
        f1=max(f1(value, y) for y in refs),
        complete=int(row["complete"]),
        available=int(bool(row["packet"])),
    )


def passage_times(v):
    meta = v["detail"]
    parts = meta.get("parts", [])
    return dict(
        parts=len(parts),
        actions=meta.get("glyphs", 0) + sum(p["stop"] == "eos" for p in parts),
        seconds=v["seconds"],
        complete=int(v["complete"]),
        available=int(bool(v["packet"])),
        capped=sum(p["stop"] == "limit" for p in parts),
    )


def observation(ref, run):
    row = run["outcomes"]
    assert ref["group"] == run["group"]
    answers = ref["zh"]["answers"]
    questions = ref["zh"]["questions"]
    same_question = normalize(questions[0], "zh") == normalize(questions[1], "zh")
    left, right = ({normalize(x, "zh") for x in group} for group in answers)
    same_ref = bool(left & right)
    full = row["writing"]
    seq = normalize(full["text"], "zh")
    n = len(seq)
    details = []
    for i in (0, 1):
        j = str(i)
        human = ref["en"]["answers"][i]
        want = answers[i]
        applicable = any(t and t in seq for t in (normalize(x, "zh") for x in want))
        replies = {}
        for key in s.PATHS:
            own = row[key + j]
            other = row[key + str(1 - i)]
            replies[key] = dict(
                **measure(own, want),
                switched=measure(other, want),
                seconds=own["seconds"],
            )
            if key in ("quote", "english"):
                before = row[key + "_selection" + j]
                replies[key].update(
                    selected=measure(before, human, "en"),
                    seconds=own["seconds"] + before["seconds"],
                    writing=passage_times(own),
                )
        details.append(
            dict(
                replies=replies,
                coverage=int(applicable),
                complete_coverage=int(applicable and full["complete"]),
            )
        )
    return dict(
        group=run["group"],
        same_question=same_question,
        same_answer=same_ref,
        paper=passage_times(full),
        written_chars=n,
        questions=details,
        acquire=sum(row[k]["seconds"] for k in ("en", "q_zh0", "q_zh1")),
        acquisition=int(all(row[k]["complete"] for k in ("en", "q_zh0", "q_zh1"))),
    )


def interval(values, indices):
    point = np.mean(values)
    mean = np.asarray(values)[indices].mean(axis=1)
    return dict(mean=float(point), ci=np.quantile(mean, [0.025, 0.975]).tolist())


def summarize(grades, writer, reentry):
    n = len(grades)
    indices = np.random.default_rng(s.SEED).integers(n, size=(DRAWS, n))
    queries = [q for entry in grades for q in entry["questions"]]
    assert len(queries) == 2 * n
    modes = {}
    eligible = {}
    for k in s.PATHS:
        x = [q["replies"][k] for q in queries]
        other = [v["switched"] for v in x]

        def mean_gain(metric):
            return interval(
                np.asarray(
                    [r[metric] - a[metric] for r, a in zip(x, other, strict=True)]
                )
                .reshape((n, 2))
                .mean(1),
                indices,
            )

        aggregate = dict(
            complete=sum(v["complete"] for v in x),
            available=sum(v["available"] for v in x),
            exact=sum(v["exact"] for v in x),
            f1=float(np.mean([v["f1"] for v in x])),
            both=sum(x[2 * i]["exact"] * x[2 * i + 1]["exact"] for i in range(n)),
            wrong_question=sum(v["exact"] for v in other),
            switched_f1=float(np.mean([v["f1"] for v in other])),
            over_switch={m: mean_gain(m) for m in ("exact", "f1")},
            seconds=sum(v["seconds"] for v in x),
        )
        if k in ("english", "quote"):
            aggregate.update(
                english_selection=sum(v["selected"]["exact"] for v in x),
                english_f1=float(np.mean([v["selected"]["f1"] for v in x])),
                english_and_answer=sum(v["selected"]["exact"] * v["exact"] for v in x),
            )
        if k in ("page", "quote", "english"):
            times = (
                [v["writing"] for v in x]
                if k != "page"
                else [v["paper"] for v in grades]
            )
            aggregate["writing"] = {
                field: sum(v[field] for v in times) for field in times[0]
            }
            if k == "page":
                aggregate["seconds"] += aggregate["writing"]["seconds"]
        modes[k] = aggregate
        if k in ("page", "quote"):
            eligible[k] = bool(
                writer
                and reentry
                and aggregate["exact"] >= 0.2 * len(x)
                and all(a["ci"][0] > 0 for a in aggregate["over_switch"].values())
            )
    gap = {}
    wins = Counter()
    for m in ("exact", "f1"):
        z = [q["replies"]["page"][m] - q["replies"]["quote"][m] for q in queries]
        gap[m] = interval(np.asarray(z).reshape((n, 2)).mean(1), indices)
        if m == "exact":
            wins.update({"page": z.count(1), "quote": z.count(-1)})
    preferred = (
        "page"
        if min(t["ci"][0] for t in gap.values()) > 0
        else ("quote" if max(t["ci"][1] for t in gap.values()) < 0 else None)
    )
    return dict(
        articles=n,
        queries=2 * n,
        answer_duplicates=sum(v["same_answer"] for v in grades),
        question_duplicates=sum(v["same_question"] for v in grades),
        acquired=sum(v["acquisition"] for v in grades),
        acquisition_s=sum(v["acquire"] for v in grades),
        modes=modes,
        coverage=sum(q["coverage"] for q in queries),
        complete_coverage=sum(q["complete_coverage"] for q in queries),
        page_minus_quote=gap,
        wins=dict(wins),
        decision=dict(
            eligible=eligible, advantage=preferred, writer=writer, reentry=reentry
        ),
    )


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "verify.py",
        *r.BIND,
        c.check(s.path("verification"), pin),
    )
    done = s.read("verification", pin)
    data = s.read("reservation", done["reservation"])
    replies = s.read("outputs", done["outputs"])
    assert (
        data["questions"] == done["questions"]
        and replies["reservation"] == done["reservation"]
    )
    grades = [
        observation(ref, row)
        for ref, row in zip(
            s.rows(data, r.REFERENCES), s.rows(replies, emit.OUTPUT), strict=True
        )
    ]
    result = summarize(grades, replies["spec"]["eligible"], done["reentry"])
    assert result["queries"] == done["questions"]
    print(
        result["decision"],
        [(k, v["exact"], v["both"]) for k, v in result["modes"].items()],
        flush=True,
    )
    s.finish(
        "score",
        t,
        b,
        verification=pin,
        outputs=done["outputs"],
        reservation=done["reservation"],
        seed=s.SEED,
        draws=DRAWS,
        files={SCORES: c.rows(s.W / SCORES, grades)},
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
