"""Join held labels to closed predictions and resample complete problem families."""

from collections import Counter, defaultdict
import sys
import numpy as np

from . import sources, panel, arithmetic as math, observe, emit, study as s
from .study import c

RULE = "6d635df3a1aab4b61125406b486d5dbcc08fc830596bd6c7b93748396a452efc"
RESULTS = "grades.gz"
VIEWS = ("typed", "picture")
ARMS = ("frozen_number", "frozen_work", "trained_number", "trained_work")
CONTRASTS = (
    ("trained_work", "frozen_work"),
    ("trained_work", "trained_number"),
    ("trained_work", "frozen_number"),
    ("trained_number", "frozen_number"),
    ("frozen_work", "frozen_number"),
)
FIELDS = ("typed", "picture", "both", "entire_typed", "entire_picture", "entire_both")
CODE = [
    s.R / "grade.py",
    s.R / "arithmetic.py",
    s.R / "reopen.py",
    s.R / "emit.py",
    s.R / "panel.py",
    s.R / "observe.py",
    "tests/test_number_grades.py",
    c.check(s.A / "scoring.md", RULE),
]


def ledger(doc):
    inputs = s.read("panel", doc["panel"])
    observations = s.read("observe", doc["observe"])
    targets = s.read("emit", doc["emit"])
    assert targets["panel"] == observations["panel"] == doc["panel"]
    # No release path can be rebound between the pixel checks and this join.
    for d in (inputs, observations, targets):
        for name in d["files"]:
            s.file(d, name)
    calls = {}
    for v in s.rows(targets, emit.REPLIES):
        k = v["model"], v["view"], v["key"]
        if k in calls:
            raise ValueError("Repeated trial")
        calls[k] = v
    assert len(calls) == 3600 and targets["requested"] == 7200
    queries = s.rows(inputs, panel.QUESTIONS)
    given = s.rows(inputs, panel.LABELS)
    records = s.rows(observations, observe.OBSERVED)
    filled = 0
    for q, a, r in zip(queries, given, records, strict=True):
        assert q["key"] == a["key"] == r["key"] and q["source"] == c.digest(q["text"])
        shared = {
            k: q[k]
            for k in ("key", "corpus", "group", "instance", "language", "fallback")
        }
        numbers = a["answer"]
        target = str(math.value(numbers))
        for view in VIEWS:
            reading = r["typed_print"] if view == "typed" else r["observed"]
            v = math.visible(q["text"], reading, numbers)
            for state in ("frozen", "trained"):
                entry = calls.pop((state, view, q["key"]))
                for mode in ("number", "work"):
                    name = state + "_" + mode
                    answer = entry["answers"].get(mode)
                    stats = math.grade(answer, mode, numbers)
                    filled += int(bool(answer))
                    assert (
                        stats["answered"]
                        + stats["empty"]
                        + stats["absent"]
                        + stats["capped"]
                        == 1
                    )
                    yield dict(
                        **shared,
                        target=target,
                        view=view,
                        arm=name,
                        source=v,
                        trial=stats,
                        status=entry["status"],
                        answer=answer and answer["output"],
                    )
    assert not calls and filled == doc["counts"]["reopened"]


def interval(vector, at):
    value = np.mean(vector)
    p = np.percentile(vector[at].mean(axis=1), [2.5, 97.5])
    return dict(point=float(value), low=float(p[0]), high=float(p[1]))


def effect(a, b, at):
    d = a - b
    gains = int((d > 0).sum())
    losses = int((d < 0).sum())
    return dict(
        **interval(d, at), more=gains, less=losses, tied=len(d) - gains - losses
    )


def summaries(rows):
    count = Counter()
    source = Counter(
        {
            k: 0
            for k in (
                "digits_intact",
                "digits_intact_correct",
                "digits_changed",
                "digits_changed_correct",
                "correct_unseen",
                "no_digits",
                "no_digits_correct",
                "fallback_problems",
                "fallback_correct",
            )
        }
    )
    for d in rows:
        count.update(d["trial"])
        v = d["source"]
        source.update(v)
        if v["unseen"]:
            source["correct_unseen"] += d["trial"]["exact"]
        if v["visible"]:
            tag = "digits_intact" if v["same"] else "digits_changed"
        else:
            tag = "no_digits"
        source[tag] += 1
        source[tag + "_correct"] += d["trial"]["exact"]
        if d["fallback"]:
            source["fallback_problems"] += 1
            source["fallback_correct"] += d["trial"]["exact"]
    assert count["requests"] == len(rows)
    return dict(counts=count, source=source)


def collective(records, n, m):
    groups = defaultdict(dict)
    truth = defaultdict(dict)
    for rec in records:
        g, i = rec["group"], rec["instance"]
        k = rec["arm"], rec["view"], i
        assert rec["arm"] in ARMS and rec["view"] in VIEWS
        assert 0 <= i < m and 0 <= g < n and k not in groups[g]
        groups[g][k] = rec
        value = truth[g].setdefault(i, rec["target"])
        assert value == rec["target"]
    assert set(groups) == set(range(n)) and all(
        len(d) == m * 8 for d in groups.values()
    )
    grid = np.random.default_rng(s.SEED).integers(n, size=(10000, n))
    different = np.asarray([len(set(truth[i].values())) >= 2 for i in range(n)], bool)
    values = {}
    outcomes = {}
    for arm in ARMS:
        blocks = {}
        overview = {}
        for view in VIEWS:
            ordered = [groups[i][arm, view, j] for i in range(n) for j in range(m)]
            overview[view] = summaries(ordered)
            blocks[view] = np.asarray(
                [r["trial"]["exact"] for r in ordered], dtype=float
            ).reshape(n, m)
        blocks["both"] = blocks["typed"] * blocks["picture"]
        family = {}
        points = {}
        for view, block in blocks.items():
            success = np.min(block, axis=1)
            family[view] = dict(
                count=int(block.sum()),
                complete=int(success.sum()),
                varied=int(success[different].sum()),
            )
            points[view] = block.mean(axis=1)
            points["entire_" + view] = success
        outcomes[arm] = dict(
            views=overview,
            families=family,
            typed_minus_pictured=effect(points["typed"], points["picture"], grid),
        )
        values[arm] = points
    differences = {}
    for left, right in CONTRASTS:
        differences[left + "_vs_" + right] = {
            field: effect(values[left][field], values[right][field], grid)
            for field in FIELDS
        }
    return dict(
        arms=outcomes,
        pairs=differences,
        families=n,
        variants=m,
        varied=int(different.sum()),
    )


def decide(report, reopened):
    def picture(k, x):
        return report[k]["pairs"]["trained_work_vs_" + x]["picture"]

    learning = picture("symbolic", "frozen_work")["low"] > 0
    process = picture("symbolic", "trained_number")["low"] > 0
    quality = (
        report["symbolic"]["arms"]["trained_work"]["views"]["picture"]["counts"][
            "exact"
        ]
        >= 240
    )
    transfer = all(picture(k, "trained_number")["point"] >= -0.05 for k in ("en", "zh"))
    return dict(
        learning=learning,
        intermediate_writing=process,
        minimum=quality,
        transfer=transfer,
        replay=reopened,
        application=all((learning, process, quality, transfer, reopened)),
    )


def main(pin):
    t, b = s.begin("result", *CODE, c.check(s.path("reopen"), pin))
    doc = s.read("reopen", pin)
    claims = list(ledger(doc))
    assert len(claims) == 7200
    report = {}
    for k, (n, m) in sources.SIZES.items():
        report[k] = collective([r for r in claims if r["corpus"] == k], n, m)
        print(
            k,
            {h: v["families"]["picture"] for h, v in report[k]["arms"].items()},
            flush=True,
        )
    decision = decide(report, doc["complete"])
    print("criteria", decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        files={RESULTS: c.rows(s.W / RESULTS, claims)},
        report=report,
        rows=len(claims),
        decision=decision,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
