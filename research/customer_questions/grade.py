"""Join the review answer column only after all printed, typed and exchanged returns."""

from collections import Counter
import sys
import numpy as np
from research.turn_memory import census
from . import study as s
from .study import c

N = 10000
SEED = 2026123103
FIELDS = (
    "positive",
    "negative",
    "f1",
    "exact",
    "declined",
    "false_decline",
    "false_answer",
    "usable",
    "failure",
    "unreadable",
)
SHAPE = tuple((a, v) for a in s.ARMS for v in s.VIEWS)
BENCH = "decline"
LEDGER = "grades.jsonl.gz"


def words(x):
    return census.norm(x).split()


def score(row, spans):
    refs = [r for r in spans if r.strip()]
    negative = not refs
    failed = row["failure"] is not None
    usable = not failed and bool((row.get("text") or "").strip())
    decline = usable and row["reject"]
    f1, exact = 0.0, 0
    if negative and decline:
        f1, exact = 1.0, 1
    if not negative and usable and not decline:
        v = words(row["text"])
        if v:
            bag = Counter(v)
            for ref in refs:
                t = words(ref)
                if t:
                    f1 = max(
                        f1, 2 * sum((bag & Counter(t)).values()) / (len(t) + len(v))
                    )
                    exact = max(exact, int(t == v))
    return [
        int(not negative),
        int(negative),
        f1,
        exact,
        int(decline and negative),
        int(decline and not negative),
        int(usable and not decline and negative),
        int(usable),
        int(failed),
        int(not usable and not failed),
    ]


def ratio(num, den):
    return np.divide(
        num, den, out=np.full(np.shape(num), np.nan, dtype="f8"), where=den > 0
    )


def rates(c):
    pos, neg, f1, exact, correct, _, _, usable, _, _ = np.moveaxis(c, -1, 0)
    tp = ratio(f1 - correct, pos)
    tn = ratio(correct, neg)
    n = pos + neg
    return dict(
        balanced=(tp + tn) / 2,
        answer_f1=tp,
        decline_accuracy=tn,
        f1=ratio(f1, n),
        positive_exact=ratio(exact - correct, pos),
        exact=ratio(exact, n),
        usable=ratio(usable, n),
    )


def table(sumrow):
    return {
        k: float(v) if np.isfinite(v) else None for k, v in rates(sumrow).items()
    } | dict(
        counts={
            k: float(v) if k == "f1" else int(v)
            for k, v in zip(FIELDS, sumrow, strict=True)
        }
    )


def bootstrap(measure, keys, n=N):
    blocks = {}
    for i, (domain, cluster) in enumerate(keys):
        row = blocks.setdefault(domain, {}).setdefault(
            cluster, np.zeros(measure.shape[1:])
        )
        row += measure[i]
    gen = np.random.Generator(np.random.PCG64(SEED))
    samples = np.zeros((n, *measure.shape[1:]))
    for group in blocks.values():
        values = np.array(list(group.values()))
        num = len(values)
        for lo in range(0, n, 64):
            m = min(n - lo, 64)
            choices = gen.integers(num, size=(m, num))
            freq = np.bincount(
                (choices + num * np.arange(m)[:, None]).ravel(), minlength=m * num
            )
            samples[lo : lo + m] += (
                freq.reshape(m, num) @ values.reshape(num, -1)
            ).reshape(m, *measure.shape[1:])
    return samples


def contrasts(row):
    p = rates(row)

    def get(a="full", v="print", k="balanced"):
        return p[k][..., SHAPE.index((a, v))]

    return dict(
        joint=get() - get("joint"),
        warm=get() - get("warm"),
        decline=get() - 0.5,
        other=get(k="answer_f1") - get(v="other", k="answer_f1"),
        typed=get() - get(v="type"),
    )


def decide(rows, keys, n=N):
    aggregate = rows.sum(axis=0)
    values = contrasts(aggregate)
    samples = contrasts(bootstrap(rows, keys, n))
    assert all(np.isfinite(v).all() for v in samples.values())
    limits = {
        k: dict(
            point=float(v), interval=np.quantile(samples[k], [0.025, 0.975]).tolist()
        )
        for k, v in values.items()
    }
    score = rates(aggregate)["usable"][SHAPE.index(("full", "print"))]
    conditions = {k: v["interval"][0] > 0 for k, v in limits.items() if k != "typed"}
    conditions["coverage"] = bool(score >= 0.95)
    return dict(
        contrasts=limits,
        conditions=conditions,
        qualifies=all(conditions.values()),
        draws=n,
        seed=SEED,
    )


def join(closure, h):
    assert closure["verified"] and c.sha(s.path("seal")) == h
    roster = s.read("sources", closure["sources"])
    layout = list(s.entries(roster, s.SOURCE))
    # Validate both archives for every reader before accessing a single annotation.
    matrix = {}
    for a in s.ARMS:
        reader = s.read(a, closure["readers"][a])
        assert reader["sources"] == closure["sources"]
        s.file(reader, a + ".zip")
        for r, req in zip(
            s.entries(reader, a + ".jsonl.gz"), s.requests(layout), strict=True
        ):
            assert all(r[k] == v for k, v in req.items())
            matrix[a, r["view"], r["i"]] = r
    assert len(matrix) == len(SHAPE) * s.TOTAL
    labels = []
    for name in s.DOMAINS:
        for r in s.raw_rows(name, (*s.FIELDS, "answers")):
            i = len(labels)
            src = layout[i]
            assert src["i"] == i and name == src["domain"]
            assert (src["page"], src["query"]) == (
                s.address(r["context"]),
                s.address(r["question"]),
            )
            assert all(
                src[k] == c.digest(r[k]) for k in ("title", "id", "context", "question")
            )
            labels.append(r["answers"]["text"] or [])
    keys = [(r["domain"], r["title"]) for r in layout]
    grades = [
        dict(
            i=i,
            domain=key[0],
            title=key[1],
            values=[score(matrix[a, v, i], labels[i]) for a, v in SHAPE],
        )
        for i, key in enumerate(keys)
    ]
    return grades, keys


def main(pin):
    t, b = s.begin(
        "result",
        s.ROOT / "grade.py",
        s.path("seal"),
        s.path("sources"),
        "research/turn_memory/census.py",
        *[s.path(a) for a in s.ARMS],
    )
    raw, keys = join(s.read("seal", pin), pin)
    arr = np.asarray([r["values"] for r in raw], np.float64)
    assert arr.shape == (s.TOTAL, len(SHAPE), len(FIELDS))
    checks = decide(arr, keys)
    totals = {}
    for scope in ("all", *s.DOMAINS):
        mask = [scope == "all" or a == scope for a, _ in keys]
        v = arr[mask].sum(axis=0)
        totals[scope] = {
            a: {view: table(v[SHAPE.index((a, view))]) for view in s.VIEWS}
            for a in s.ARMS
        }
        all_decline = float(v[0, 1] / sum(mask))
        totals[scope][BENCH] = dict(
            f1=all_decline,
            exact=all_decline,
            balanced=0.5 if min(v[0, :2]) > 0 else None,
        )
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        summary=totals,
        columns=FIELDS,
        order=SHAPE,
        files={LEDGER: c.rows(s.WORK / LEDGER, raw)},
        **checks,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
