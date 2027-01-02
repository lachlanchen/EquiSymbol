"""Compare answers and non-answers separately after full packet verification."""

from collections import defaultdict, Counter
import sys
import numpy as np
from research.answer_runs import grade, audit, camera
from research.full_script import study as wide, responses
from . import study as s, verify, emit, enroll
from .study import previous as old, c

BY = "scores.jsonl.gz"
ARMS = ("parent", "candidate")
SIZE = 10000
CODE = [*verify.CODE, *grade.CODES, old.R / "audit.py", s.R / "grade.py"]


def eligible(doc):
    # Close both cohorts, including all candidate outputs, before any key.
    record = s.read("outputs", doc["outputs"])
    viewed = s.read("camera", record["camera"])
    lesson = s.read("course", viewed["course"])
    assert (
        record["inputs"] == sum(doc["panels"].values())
        and record["earlier"] == doc["earlier"]
    )
    for item in (record, viewed):
        for k in item["files"]:
            s.file(item, k)
    assert lesson["panel"]["qualified"]
    result = wide.read("score", record["earlier"])
    earlier = wide.read("responses", result["responses"])
    older = old.read("camera", s.CAMERA)
    assert earlier["camera"] == s.CAMERA
    return record, lesson, viewed, result, earlier, older


def targets(doc):
    record, lesson, view, result, hist, older = eligible(doc)
    seen = s.rows(record, emit.OUTPUT)
    for v, w in zip(
        s.rows(lesson, enroll.REF), s.rows(view, camera.SOURCES), strict=True
    ):
        item = next(seen)
        assert item["panel"] == "second" and item["index"] == w["index"] == v["index"]
        assert item["page"] == w["page"] and item["question"] == w["question"]
        assert all(v[k] == t for k, t in w["case"].items())
        yield (
            item,
            "second",
            v["group"],
            "zh",
            v["yes"],
            v["gold"],
            item["arms"].get("parent"),
        )
    key = audit.answers()
    for a, w, item in zip(
        wide.rows(hist, responses.RECORDS),
        old.rows(older, camera.SOURCES),
        seen,
        strict=True,
    ):
        assert item["panel"] == "repeated" and item["index"] == a["index"] == w["index"]
        assert item["page"] == w["page"] and item["question"] == w["question"]
        assert (
            item["extended"] == a["changed"] and bool(item["missing"]) == a["missing"]
        )
        q = w["case"]
        yes, gold = key(q)
        group = q["id"] if q["part"] == "museum" else q["group"]
        yield item, grade.panel_id(q), group, q["lang"], yes, gold, a["reply"]


def scored(t):
    for v, name, group, lang, yes, gold, prior in t:
        present = v["arms"].get("candidate")
        stats = {}
        for k, x in zip(ARMS, (prior, present), strict=True):
            stats[k] = grade.grade_line(x, gold, yes, lang, "trained_page")
        yield dict(
            index=v["index"],
            group=group,
            panel=name,
            positive=yes,
            extended=v["extended"],
            stats=stats,
            same=(prior is None and present is None)
            or (
                prior is not None
                and present is not None
                and all(
                    prior[k] == present[k]
                    for k in ("stop", "packet", "interval", "quote")
                )
            ),
        )


def values(rows):
    def pair(positive):
        return [v for v in rows if v["positive"] == positive]

    def measure(k):
        return dict(
            exact=sum(x["stats"][k]["exact"] for x in yes),
            refused=sum(x["stats"][k]["decline"] for x in no),
            positive_refused=sum(x["stats"][k]["decline"] for x in yes),
            shown=sum(v["stats"][k]["show"] for v in rows),
            missed=sum(v["stats"][k]["unavailable"] for v in rows),
            f1=sum(v["stats"][k]["f1"] for v in yes) / len(yes),
        )

    yes, no = pair(True), pair(False)
    names = list(dict.fromkeys(x["group"] for x in rows))
    groups = {k: i for i, k in enumerate(names)}
    marks = np.zeros((len(groups), 2, 3), dtype=np.int64)
    transitions = Counter()
    for v in rows:
        a, b = (v["stats"][k]["ok"] for k in ARMS)
        marks[groups[v["group"]], int(v["positive"])] += (1, a, b)
        sign = "positive" if v["positive"] else "negative"
        transitions[
            sign + "_" + ("gain" if b > a else "loss" if b < a else "same")
        ] += 1
    n = len(groups)
    weight = np.random.Generator(np.random.PCG64(s.SEED)).multinomial(
        n, [1 / n] * n, size=SIZE
    )
    draw = (weight @ marks.reshape(n, 6)).reshape(SIZE, 2, 3)
    avg = []
    simulation = []
    scores = {}

    def stats(base, sample):
        delta = sample[:, 1] - sample[:, 0]
        low, high = np.quantile(delta, [0.025, 0.975])
        return dict(
            parent=float(base[0]),
            candidate=float(base[1]),
            difference=float(base[1] - base[0]),
            low=float(low),
            high=float(high),
        )

    for i, name in enumerate(("negative", "positive")):
        a = marks[:, i].sum(0)
        if a[0]:
            assert np.all(draw[:, i, 0] > 0)
            curr = a[1:] / a[0]
            sample = draw[:, i, 1:] / draw[:, i, :1]
            simulation.append(sample)
            avg.append(curr)
            scores[name] = stats(curr, sample)
    if no:
        scores["balanced"] = stats(np.mean(avg, axis=0), np.mean(simulation, axis=0))
    return dict(
        inputs=len(rows),
        positive=len(yes),
        negative=len(no),
        groups=n,
        totals={k: measure(k) for k in ARMS},
        changes=dict(transitions),
        comparisons=scores,
        same=sum(v["same"] for v in rows),
        extended=sum(v["extended"] for v in rows),
    )


def decide(table):
    second = table["second"]
    q = second["comparisons"]
    primary = dict(
        coverage=min(second["positive"], second["negative"]) >= 80,
        gain=q["positive"]["low"] > 0,
        positive=q["positive"]["candidate"] >= 0.5,
        refusal=q["negative"]["candidate"] >= 0.5,
        balanced=q["balanced"]["low"] > 0,
        repeat=table["support_external"]["comparisons"]["positive"]["difference"] > 0,
    )
    keep = {}
    for key, g in table.items():
        if key == "second":
            continue
        delta = g["comparisons"]
        if key != "support_external":
            keep[key + "_positive"] = bool(delta["positive"]["difference"] >= -0.03)
        if "negative" in delta:
            keep[key + "_negative"] = bool(delta["negative"]["difference"] >= -0.03)
        if key == "museum_wrong":
            keep[key + "_no_extra"] = (
                g["totals"]["candidate"]["shown"] <= g["totals"]["parent"]["shown"]
            )
    return dict(
        primary=primary,
        retention=keep,
        passed=all(primary.values()),
        eligible=all(primary.values()) and all(keep.values()),
    )


def main(pin):
    t, b = s.begin("score", *CODE, c.check(s.path("verification"), pin))
    checked = s.read("verification", pin)
    rows = list(scored(targets(checked)))
    assert len(rows) == sum(checked["panels"].values())
    earlier = wide.read("score", checked["earlier"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"]].append(row)
    table = {name: values(group) for name, group in groups.items()}
    assert set(table) == {"second", *earlier["panels"]}
    for name, z in earlier["panels"].items():
        prior = z["outcomes"]["trained_page"]
        replay = table[name]["totals"]["parent"]
        assert all(prior[k] == replay[k] for k in ("shown", "exact", "refused"))
        assert abs(prior["positive_f1"] - replay["f1"]) < 1e-12
    decision = decide(table)
    print(table["second"], decision, flush=True)
    files = {BY: c.rows(s.W / BY, rows)}
    s.finish(
        "score",
        t,
        b,
        files=files,
        verification=pin,
        outputs=checked["outputs"],
        metrics=table,
        seed=s.SEED,
        draws=SIZE,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
