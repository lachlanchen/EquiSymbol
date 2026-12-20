"""After three independently archived visual runs, compare complete free answers."""

from __future__ import annotations

from collections import defaultdict, Counter
import math
import sys

import numpy as np

from . import common as c, capture

CODE = c.R / "grade.py"
PAIRED = ("book", "reading")
MAIN = ("reading", "book", "wmt22/en-zh", "wmt22/zh-en", "chart/test", "science/test")
SCORES = c.W / "scores.jsonl.gz"
SEED = c.SEED
REPEATS = 10000
PRIMARY = "photograph"


def compact(text):
    return "".join(text.split())


def chrf(answer, target):
    a, b = compact(answer), compact(target)
    p = []
    r = []

    def grams(s, n):
        return Counter(s[i : i + n] for i in range(len(s) + 1 - n))

    for n in range(1, 1 + min(6, len(a), len(b))):
        overlap = sum((grams(a, n) & grams(b, n)).values())
        p.append(overlap / (len(a) + 1 - n))
        r.append(overlap / (len(b) + 1 - n))
    if not p or not sum(p):
        return 0.0
    P, R = sum(p) / len(p), sum(r) / len(r)
    return 5 * P * R / (4 * P + R)


def rate(rec, case, targets):
    task = case["task"]
    normal = compact if task in ("reading", "wmt22") else c.normalize
    text = rec["text"]
    clean = text is not None and rec["stop"] in c.STOP
    assert rec["valid"] == clean
    if task == "wmt22" and len(targets) != 1:
        raise ValueError("Expected exactly one official A reference")
    exact = bool(
        clean and normal(text) and any(normal(text) == normal(a) for a in targets)
    )
    score = chrf(text, targets[0]) if clean and task == "wmt22" else float(exact)
    return dict(
        exact=exact,
        clean=clean,
        stop=rec["stop"],
        score=score,
        blank=not (text or "").strip(),
        malformed=text is None,
        output=rec["visible"],
        feedback=len(rec["feedback"]),
        size=rec["size"],
    )


def open_panel(pin):
    meta = c.closed("freeze.json", pin)
    if set(meta["arms"]) != set(c.ARMS) or set(meta["replay"]) != set(c.ARMS):
        raise ValueError("Missing comparison")
    cases = c.roster(meta["panel"])
    info = c.closed("panel.json", meta["panel"])
    expected = {
        (x["id"], v)
        for x in cases
        for v in c.VIEWS
        if v != "typed" or x["task"] in ("wmt22", "reading")
    }
    assert len(expected) == 3271 and len(cases) == 1165
    outputs = {}
    for arm in c.ARMS:
        receipt = meta["arms"][arm]
        dest, _ = capture.identify(arm)
        assert meta["bindings"][str(dest)] == receipt
        spec, _ = capture.open_files(arm, receipt)
        assert spec["requests"] == meta["replay"][arm]["count"] == len(expected)
        assert spec["bindings"][str(c.E / "panel.json")] == meta["panel"]
        seq = capture.outputs(arm, receipt)
        outputs[arm] = {(item["id"], item["view"]): item["record"] for item in seq}
        if set(outputs[arm]) != expected or len(seq) != len(expected):
            raise ValueError("Unauthenticated evaluation set")
    # No file containing the task references is opened above.
    f = "references.jsonl.gz"
    truth = list(c.consume(c.W / f, info["private"][f]))
    assert [q["id"] for q in truth] == [x["id"] for x in cases]
    return cases, outputs, truth


def evaluate(cases, outputs, truth):
    for case, refs in zip(cases, truth, strict=True):
        assert refs["id"] == case["id"] and all(x.strip() for x in refs["answers"])
        scores = {}
        for arm in c.ARMS:
            views = {}
            for v in c.VIEWS:
                k = (case["id"], v)
                if k in outputs[arm]:
                    views[v] = rate(outputs[arm][k], case, refs["answers"])
            scores[arm] = views
        yield {
            **{k: case[k] for k in ("task", "id", "subset", "language", "family")},
            "slot": case.get("slot"),
            "genre": case.get("genre"),
            "scores": scores,
        }


def interval(d):
    d = np.array(d, dtype=np.float64)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Missing or invalid families")
    rng = np.random.Generator(np.random.PCG64(SEED))
    if d.max() == d.min():
        lower = upper = float(d[0])
    else:
        dist = d[rng.integers(len(d), size=(REPEATS, len(d)))].mean(axis=1)
        lower, upper = map(float, np.percentile(dist, [2.5, 97.5]))
    return dict(
        mean=float(d.mean()),
        lower=lower,
        upper=upper,
        n=len(d),
        wins=int(sum(d > 0)),
        losses=int(sum(d < 0)),
        ties=int(sum(d == 0)),
    )


def summarize(rows):
    task = rows[0]["task"]
    members = defaultdict(list)
    for i, d in enumerate(rows):
        assert d["task"] == task
        members[d["family"]].append(i)
    if task in PAIRED:
        assert all(
            len(ids) == 2 and {rows[i]["slot"] for i in ids} == {0, 1}
            for ids in members.values()
        )
    group = defaultdict(dict)
    metrics = {}
    for arm in c.ARMS:
        metrics[arm] = {}
        for view in rows[0]["scores"][arm]:
            values = [r["scores"][arm][view] for r in rows]
            # Chart repeats, if any, stay together during resampling.
            if task in PAIRED:
                primary = [
                    float(all(values[i]["exact"] for i in ids))
                    for ids in members.values()
                ]
            else:
                primary = [
                    math.fsum(values[i]["score"] for i in ids) / len(ids)
                    for ids in members.values()
                ]
            group[arm][view] = np.array(primary)
            m = dict(
                exact=sum(v["exact"] for v in values),
                score=math.fsum(v["score"] for v in values) / len(values),
                family_mean=math.fsum(primary) / len(primary),
                blank=sum(v["blank"] for v in values),
                malformed=sum(v["malformed"] for v in values),
                clean=sum(v["clean"] for v in values),
                stops=Counter(v["stop"] for v in values),
                feedback=sum(v["feedback"] for v in values),
                glyphs=sum(v["size"] for v in values),
                changed=sum(
                    v["output"] != r["scores"][arm][PRIMARY]["output"]
                    for r, v in zip(rows, values, strict=True)
                ),
            )
            if task in PAIRED:
                m["both"] = int(sum(primary))
                m["different"] = sum(
                    len({values[i]["output"] for i in ids}) > 1
                    for ids in members.values()
                )
            metrics[arm][view] = m
    contrasts = {}
    for i, arm in enumerate(c.ARMS):
        for prev in c.ARMS[:i]:
            for view in group[arm]:
                key = f"{arm}-{prev}/{view}"
                contrasts[key] = interval(group[arm][view] - group[prev][view])
        for view in group[arm]:
            if view != PRIMARY:
                key = f"{arm}/photograph-{view}"
                contrasts[key] = interval(group[arm][PRIMARY] - group[arm][view])
    return dict(n=len(rows), families=len(members), metrics=metrics, paired=contrasts)


def aggregate(rows):
    tasks = defaultdict(list)
    for d in rows:
        task = d["task"]
        sub = d["subset"]
        tasks[task + "/" + sub].append(d)
        if task in PAIRED:
            tasks[task].append(d)
        if task == "reading":
            tasks[task + "/" + d["language"]].append(d)
        if task == "wmt22":
            tasks[task + "/" + sub + "/" + d["genre"]].append(d)
    return {k: summarize(v) for k, v in tasks.items()}


def conditions(metrics, arm, base):
    if arm == base or arm not in c.ARMS[1:] or base not in c.ARMS:
        raise ValueError("Invalid comparison")
    tests = {}
    comparison = f"{arm}-{base}/photograph"

    def lower(key, comparison, minimum):
        limit = metrics[key]["paired"][comparison]["lower"]
        tests[key + "/" + comparison] = {
            "value": limit,
            "operator": ">",
            "threshold": minimum,
            "pass": limit > minimum,
        }

    lower("reading", comparison, 0.0)
    lower("book", comparison, -0.05)
    for key in ("wmt22/en-zh", "wmt22/zh-en"):
        lower(key, comparison, -0.02)
        if base == "untouched":
            lower(key, arm + "/photograph-replacement", 0.0)
    if base == "untouched":
        for key in MAIN:
            cohort = metrics[key]
            m = cohort["metrics"]
            u = m[arm][PRIMARY]
            rate = u["clean"] / cohort["n"]
            tests[key + "/stops"] = {
                "value": rate,
                "threshold": 0.95,
                "operator": ">=",
                "pass": rate >= 0.95,
            }
            if key.endswith("/test"):
                diff = u["exact"] - m[base][PRIMARY]["exact"]
                tests[key + "/retained"] = {
                    "value": diff,
                    "threshold": -2,
                    "operator": ">=",
                    "pass": diff >= -2,
                }
    return dict(passed=all(t["pass"] for t in tests.values()), tests=tests)


def run(pin):
    t = c.start()
    cases, outputs, truth = open_panel(pin)
    rows = list(evaluate(cases, outputs, truth))
    grade = c.rows(SCORES, rows)
    assert list(c.consume(SCORES, grade)) == rows
    metrics = aggregate(rows)
    decision = {
        f"{a}-{b}": conditions(metrics, a, b)
        for a, b in [
            ("predict", "untouched"),
            ("predict", "answers"),
            ("answers", "untouched"),
        ]
    }
    decision["pass"] = decision["predict-untouched"]["passed"]
    decision["prediction_effect"] = decision["predict-answers"]["passed"]
    decision["deployed"] = False
    print("decision", decision["pass"], decision["prediction_effect"], flush=True)
    meta = c.read(c.E / "freeze.json", pin)
    result = dict(
        bindings={**meta["bindings"], str(c.E / "freeze.json"): pin, **c.pins([CODE])},
        freeze=pin,
        metrics=metrics,
        decision=decision,
        scores=grade,
        seed=SEED,
        draws=REPEATS,
        cost=c.cost(t),
    )
    print("score", c.save(c.E / "result.json", result), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
