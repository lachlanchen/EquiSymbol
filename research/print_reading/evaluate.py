"""Score only after all original, recovered, joint and keyboard answers are frozen."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.visual_retention import report as earlier
from . import learn
from .closure import verified, key
from .collect import C, E, W, c, s, q, frames, HELD, TYPED

CHOICE = "choice"
PHOTO = "photo"
ARMS = (*q.VIEWS, CHOICE)
SCORES = (*ARMS, TYPED)
REPS = 10_000
LEDGER = W / "outcomes.jsonl.gz"
STUDY = E / "result.json"


def measured(old, obs, actual, refs, official):
    group = obs["group"]
    if old:
        x = earlier.rate(group, actual["record"], refs[obs["id"]], official)
        return dict(
            hit=x["hit"],
            stop=x["stop"],
            valid=x["readable"],
            hash=actual["record"]["visible"],
            loose=x.get("last_number_correct", x.get("loose", x["hit"])),
            working=False,
        )
    return learn.assess(group, actual, refs[obs["id"]])


def join(pin):
    study = verified(HELD, pin)
    issue = c.read(learn.ASSIGNMENT, study["choices"])
    c.verify(issue["bindings"])
    assert issue["camera"] == study["camera"]
    panel = issue["panel"]
    model = learn.restore(issue["fit"])
    outputs = learn.matrix(study)
    rows, _ = frames.verified(HELD, study["camera"])
    registered = list(c.consume(learn.CHOICES, issue["choices"]))
    assert len(rows) == len(registered) == issue["n"]
    selected = {}
    for x, r in zip(rows, registered, strict=True):
        arm, values = model.predict(x["eye"]["features"])
        assert (arm, values, key(x), x["frame"]) == (
            r["selected"],
            r["values"],
            key(r),
            r["frame"],
        )
        selected[key(x)] = arm
    assert len(selected) == len(rows)
    assert all(set(outputs[a]) == set(selected) for a in q.VIEWS)
    assert set(outputs[TYPED]) == {(k, TYPED) for k, v in selected}
    refs = learn.reference(s.TEST, panel, study)
    before, _ = s.prior.restore(s.old.REPEATED)
    old, official, source = earlier.gold(before)
    assert not set(refs).intersection(old)
    results = []
    for x in rows:
        k = key(x)
        historical = x["split"] == s.AGAIN
        observed = {}
        for method in (*q.VIEWS, TYPED):
            request = (x["id"], TYPED) if method == TYPED else k
            answer = outputs[method][request]
            assert x["id"] == answer["id"] and x["group"] == answer["group"]
            observed[method] = measured(
                historical, x, answer, old if historical else refs, official
            ) | dict(effective=answer["effective"], fallback=answer["fallback"])
        choice = selected[k]
        observed[CHOICE] = observed[choice]
        results.append(
            dict(
                id=x["id"],
                group=x["group"],
                view=x["view"],
                frame=x["frame"],
                decision=choice,
                scores=observed,
            )
        )
    return results, source, study, issue


def stats(diff, estimate):
    return dict(
        n=len(diff),
        mean=float(diff.mean()),
        gains=int(np.count_nonzero(diff > 0)),
        losses=int(np.count_nonzero(diff < 0)),
        ci95=np.percentile(estimate, [2.5, 97.5]).tolist(),
    )


def contrast(scores):
    clean = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    n = len(clean[PHOTO])
    assert n and all(len(v) == n for v in clean.values())
    d = {
        a + "-" + b: clean[a] - clean[b]
        for a, b in (
            (CHOICE, PHOTO),
            (CHOICE, "marks"),
            (CHOICE, "together"),
            ("marks", PHOTO),
            ("together", PHOTO),
            (TYPED, PHOTO),
        )
    }
    g = np.random.default_rng(s.SEED)
    number = {k: [] for k in d}
    for _ in range(REPS // 200):
        indices = g.integers(n, size=(200, n))
        for k, v in d.items():
            number[k].append(v[indices].mean(1))
    return {k: stats(v, np.concatenate(number[k])) for k, v in d.items()}


def combine(groups):
    g = np.random.default_rng(s.SEED)
    boot = {a: np.zeros(REPS) for a in q.VIEWS}
    est = {a: [] for a in q.VIEWS}
    for group in s.GROUPS:
        table = groups[group]
        n = len(table[PHOTO])
        i = g.integers(n, size=(REPS, n))
        for a in q.VIEWS:
            d = np.subtract(table[CHOICE], table[a], dtype=float)
            boot[a] += d[i].mean(1) / len(s.GROUPS)
            est[a].append(float(d.mean()))
    return {
        a: dict(
            mean=float(np.mean(est[a])),
            ci95=np.percentile(boot[a], [2.5, 97.5]).tolist(),
        )
        for a in q.VIEWS
    }


def within(rows, unit):
    answers = []
    which = Counter()
    for x in rows:
        outcomes = x["scores"]
        assert outcomes[CHOICE] == outcomes[x["decision"]]
        assert x["decision"] in q.VIEWS
        answers.append(outcomes)
        which[x["decision"]] += 1
    hist = {}
    for a in SCORES:
        sequence = [r[a] for r in answers]
        hist[a] = dict(
            stops=Counter(r["stop"] for r in sequence),
            fallbacks=sum(bool(r["fallback"]) for r in sequence),
            **{
                k: sum(int(r[k]) for r in sequence)
                for k in ("hit", "loose", "working", "valid")
            },
        )
    by_method = {a: [r[a]["hit"] for r in answers] for a in SCORES}
    return dict(
        n=len(rows),
        unit=unit,
        selection=which,
        metrics=hist,
        paired=contrast(by_method),
        possible=sum(any(r[a]["hit"] for a in q.VIEWS) for r in answers),
    )


def paired(rows):
    data = defaultdict(list)
    for r in rows:
        data[r["id"]].append(r)
    for pair in data.values():
        assert [x["view"] for x in pair] == list(frames.VIEWS)
        assert pair[0]["scores"][TYPED] == pair[1]["scores"][TYPED]

    def right(x, a):
        return x["scores"][a]["hit"]

    both = {
        a: [all(right(x, a) for x in pair) for pair in data.values()] for a in SCORES
    }
    single = {a: sum(both[a]) for a in q.VIEWS}
    together = sum(any(both[a][i] for a in q.VIEWS) for i in range(len(data)))
    best = sum(
        all(any(right(x, a) for a in q.VIEWS) for x in pair) for pair in data.values()
    )
    count = {a: sum(int(k) for k in v) for a, v in both.items()}
    assert max(single.values()) <= together <= best and count[CHOICE] <= best
    metric = dict(
        n=len(data),
        exact=count,
        paired=contrast(both),
        best_fixed=max(single.values()),
        possible_one_choice_per_stem=together,
        possible_per_image=best,
        gap=best - max(single.values()),
    )
    return both, metric


def assess(results):
    new = {}
    old = {}
    conditions = {}
    methods = {}
    by = defaultdict(list)
    for row in results:
        by[row["group"]].append(row)
    assert set(by) == set(s.GROUPS + s.OLD)
    for group in s.GROUPS:
        rows = by[group]
        methods[group], metric = paired(rows)
        new[group] = dict(
            joint=metric,
            **{
                k: within([x for x in rows if x["view"] == k], "problem")
                for k in frames.VIEWS
            },
        )
        comp = metric["paired"]["choice-photo"]
        conditions[group] = (
            comp["ci95"][0] > 0 if group in s.NUMBERS else comp["mean"] >= -0.02
        )
    for group in s.OLD:
        rows = by[group]
        old[group] = within(rows, "pictured")
        conditions[group] = old[group]["paired"]["choice-photo"]["mean"] >= -0.02
    equal = combine(methods)
    good = all(conditions.values())
    return dict(
        primary=new,
        retention=old,
        choice_gain=equal,
        decision=dict(
            conditions=conditions,
            passed=good,
            arithmetic=all(conditions[n] for n in s.NUMBERS),
            learning=good and all(v["ci95"][0] > 0 for v in equal.values()),
            default=PHOTO,
        ),
    )


def evaluate(pin):
    start = c.start()
    if STUDY.exists() or LEDGER.exists():
        raise FileExistsError(STUDY)
    rows, files, study, decisions = join(pin)
    measurements = assess(rows)
    panel = c.read(E / "selection.json", decisions["panel"])
    seen = {
        r["id"]: r["masked"] for r in panel["items"] if r["id"].startswith("test/zh/")
    }
    assert set(seen) == {x["id"] for x in rows if x["group"] == "zh"}
    assert sum(seen.values()) == 27
    measurements["chinese_pattern_check"] = {
        label: paired([x for x in rows if x["id"] in seen and seen[x["id"]] is status])[
            1
        ]
        for label, status in (("repeated", True), ("novel", False))
    }
    pins = {
        **files,
        str(E / "freeze-held.json"): pin,
        str(learn.ASSIGNMENT): study["choices"],
        str(E / "selection.json"): decisions["panel"],
        **c.pins(
            [
                C / "evaluate.py",
                C / "learn.py",
                C / "closure.py",
                s.prior.C / "report.py",
                "research/public_qa_score.py",
            ]
        ),
    }
    c.verify(pins)
    assert verified(HELD, pin) == study
    h = c.rows(LEDGER, rows)
    assert list(c.consume(LEDGER, h)) == rows
    result = dict(
        freeze=pin,
        bindings=pins,
        seed=s.SEED,
        draws=REPS,
        scores=h,
        n=len(rows),
        cost=c.cost(start),
        **measurements,
    )
    print("result", c.save(STUDY, result), result["decision"])


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
