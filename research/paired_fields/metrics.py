"""Compare both lines under the eight presentations of a pair."""

from collections import Counter, defaultdict
import numpy as np

from .messages import VIEWS
from .study import ARMS, FITS, SEED, clean, c


def keys(gold):
    if len(gold) != 2 or any(len(p) != 2 for p in gold):
        raise ValueError("Need both reference roles on each picture")
    return tuple(
        frozenset(clean(t) for t in choices if clean(t))
        for page in gold
        for choices in page
    )


def unambiguous(groups):
    return all(groups) and sum(map(len, groups)) == len(set.union(set(), *groups))


def decision(record, v, refs):
    text = record["text"]
    valid = text is not None and record["stop"] in c.STOP
    if valid != record["valid"]:
        raise ValueError("Inconsistent final mark")
    lines = tuple(map(clean, text.splitlines())) if valid else ()
    fmt = len(lines) == 2 and all(lines)
    distinct = unambiguous(refs)
    a = v.first * 2 + v.field
    b = a ^ 2

    def matches(i, j):
        return fmt and lines[0] in refs[i] and lines[1] in refs[j]

    first = fmt and lines[0] in refs[a]
    second = fmt and lines[1] in refs[b]
    both = first and second
    if not valid:
        error = "cap" if record["stop"] == "cap" else "unknown"
    elif not fmt:
        error = "layout"
    elif both:
        error = "correct"
    elif not distinct:
        error = "incomplete" if not all(refs) else "overlap"
    elif matches(b, a):
        error = "order"
    elif matches(a ^ 1, b ^ 1):
        error = "field"
    elif matches(b ^ 1, a ^ 1):
        error = "both"
    elif any(all(s in line for s in lines) for line in refs):
        error = "repeat"
    elif first or second:
        error = "one"
    else:
        error = "other"
    return dict(
        valid=valid,
        layout=fmt,
        first=first,
        second=second,
        both=both,
        repeat=fmt and lines[0] == lines[1],
        error=error,
    )


def eight(answers, refs):
    if len(answers) != 8:
        raise ValueError("Incomplete pair")
    labels = [decision(r, v, refs) for r, v in zip(answers, VIEWS, strict=True)]
    bits = [x["both"] for x in labels]
    four = [all(b for b, v in zip(bits, VIEWS) if v.field == f) for f in (0, 1)]
    same_direction = [
        all(b for b, v in zip(bits, VIEWS) if v.reverse == k) for k in (0, 1)
    ]
    # Reading both orders with both fields correctly at a fixed physical layout.
    same_display = [
        all(b for b, v in zip(bits, VIEWS) if v.display == k) for k in (0, 1)
    ]
    stats = {
        k: sum(x[k] for x in labels)
        for k in ("first", "second", "both", "valid", "layout", "repeat")
    }
    return dict(
        **stats,
        correct=all(bits),
        by_field=four,
        by_direction=same_direction,
        by_display=same_display,
        view=labels,
    )


def summarize(rows, arm):
    keys = ("correct", "first", "second", "both", "layout", "repeat", "valid")
    return dict(
        groups=len(rows),
        questions=len(rows) * 8,
        values=len(rows) * 16,
        distinguishable=sum(x["distinct"] for x in rows),
        ready=sum(x["complete"] for x in rows),
        values_right=sum(
            x["scores"][arm]["first"] + x["scores"][arm]["second"] for x in rows
        ),
        **{k: sum(x["scores"][arm][k] for x in rows) for k in keys},
        **{
            k: [sum(x["scores"][arm][k][j] for x in rows) for j in range(2)]
            for k in ("by_field", "by_direction", "by_display")
        },
        when_distinct=Counter(
            entry["error"]
            for x in rows
            if x["distinct"]
            for entry in x["scores"][arm]["view"]
        ),
        correct_by_view=[
            sum(x["scores"][arm]["view"][i]["both"] for x in rows) for i in range(8)
        ],
    )


def bootstrap(groups, arms=ARMS, seed=SEED):
    """Matrices of all-eight wins. Each independent stratum gets equal weight."""
    if not groups:
        raise ValueError("Need at least one cohort")
    order = np.random.Generator(np.random.PCG64(seed))
    draws = []
    avg = []
    for m in groups:
        if (
            m.ndim != 2
            or not len(m)
            or m.shape[1] != len(arms)
            or not np.isfinite(m).all()
        ):
            raise ValueError("Incorrect pair matrix")
        avg.append(m.mean(0))
        index = order.integers(len(m), size=(10000, len(m)))
        draws.append(m[index].mean(1))
    totals = np.mean(draws, 0)
    mean = np.mean(avg, 0)
    result = {}
    for i, v in enumerate(arms):
        gaps = {}
        for j in range(i):
            q = np.quantile(totals[:, i] - totals[:, j], [0.025, 0.975])
            gaps[arms[j]] = dict(diff=float(mean[i] - mean[j]), ci=q.tolist())
        result[v] = dict(average=float(mean[i]), minus=gaps)
    return result


def matrix(rows, arms):
    return np.array(
        [[r["scores"][a]["correct"] for a in arms] for r in rows], dtype=np.float64
    )


def measure(rows, arms=ARMS):
    groups = defaultdict(list)
    for row in rows:
        groups[row["topic"], row["lang"]].append(row)
    out = {}
    for (topic, lang), part in groups.items():
        out[topic + "/" + lang] = {arm: summarize(part, arm) for arm in arms}
    a, b = (groups["form", lang] for lang in ("en", "zh"))
    if (
        not a
        or len(set(x["key"] for x in a)) != len(a)
        or [r["key"] for r in a] != [r["key"] for r in b]
    ):
        raise ValueError("Cannot average both languages of each receipt pair")
    ap, bp = matrix(a, arms), matrix(b, arms)
    vs = bootstrap([(ap + bp) / 2], arms)
    both = {arm: int((ap[:, i] * bp[:, i]).sum()) for i, arm in enumerate(arms)}
    middle = [matrix(groups["passage", language], arms) for language in ("en", "zh")]
    pv = bootstrap(middle, arms)
    return dict(detail=out, form=vs, passage=pv, all_sixteen=both)


def choose(results):
    keys = ("form", "passage")

    def above(a, b, k):
        return results[k][a]["minus"][b]["ci"][0] > 0

    passed = {a: {k: above(a, "public", k) for k in keys} for a in FITS}
    stronger = all(above("match", "answer", k) for k in keys)
    eligible = [a for a in FITS if all(passed[a].values())]
    if not eligible:
        choice = "public"
    else:
        choice = "match" if stronger and "match" in eligible else eligible[0]
    return dict(
        gates=passed, cross_prediction=stronger, eligible=eligible, selected=choice
    )
