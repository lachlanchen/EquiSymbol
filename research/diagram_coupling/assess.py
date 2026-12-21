"""Grade the fixed four-way task after all releases close.

Resampling clusters are complete RGB diagrams. Each question has weight one
within a sampled copy of its diagram. Public tables contain only aggregates.
"""

from collections import Counter
import sys
import numpy as np

from research.visual_dialogue import common as c
from . import study as s, deck, audit, emit as e, series as r, edition

FILE = s.PRIVATE / "grades.jsonl.gz"
DRAWS = 10000
PRIMARY = ("printed", "conventional", "exchanged")
OMISSIONS = tuple(f"omit{i}" for i in range(4))
READINGS = tuple((a, k) for a in s.ARMS for k in r.views(a))
FREE = tuple((a, "first_" + k) for a in s.ARMS for k in r.PAIR)


def key(arm, tag):
    return arm + "/" + tag


def verified(pin):
    closure = s.read("sealed", pin)
    if closure["measurements"] != 55584:
        raise ValueError("All four readers and controls required")
    items, bindings = audit.releases(closure["arms"])
    if not all(closure["bindings"].get(f) == v for f, v in bindings.items()):
        raise ValueError("Release changed")
    source = closure["source"]
    rows = deck.roster(source)
    for arm, item in items.items():
        assert item["source"] == source
        assert closure["checked"][arm]["rows"] == len(rows) == s.N
        if len(item["blocks"]) != len({r["rgb"] for r in rows}):
            raise ValueError("Missing diagram record")
        for k, v in enumerate(item["blocks"]):
            c.check(e.block(arm, k), v)
        c.check(e.folder(arm) / "decisions.jsonl.gz", item["ledger"])
    return rows, items, closure


def votes(items):
    bank = {}
    for arm, item in items.items():
        bank[arm] = c.consume(e.folder(arm) / "decisions.jsonl.gz", item["ledger"])
    for g in zip(*bank.values(), strict=True):
        yield dict(zip(bank, g, strict=True))


def targets():
    import pyarrow.parquet as pq

    for p in edition.verified():
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=64, columns=["question", "options", "answer"], use_threads=False
        ):
            for q in batch.to_pylist():
                if str(q["answer"]) not in list("0123"):
                    raise ValueError("Expected the edition's original zero-based index")
                yield (
                    c.digest(q["question"]),
                    list(map(c.digest, q["options"])),
                    int(q["answer"]),
                )


def grade(x, decision, choice):
    values = {}
    for a, rec in decision.items():
        assert (x["row"], x["source"], x["question"]) == (
            rec["row"],
            rec["source"],
            rec["question"],
        )
        for method, pick in rec["arms"].items():
            j = pick["index"]
            assert pick["stream"] == x["packets"][j]["stream"]
            values[key(a, method)] = j
        for method in r.PAIR:
            m = rec["measure"][method]
            values[key(a, "first_" + method)] = m["command"] if m["raw_legal"] else -1
    assert set(values) == {key(a, k) for a, k in READINGS + FREE}
    chosen = decision["ink"]
    levels = chosen["decomposition"]
    breakdown = chosen["identity"]
    strict = breakdown["stable"]
    if strict:
        assert all(values[key("ink", k)] == values["ink/crossed"] for k in OMISSIONS)
    return dict(
        row=x["row"],
        rgb=x["rgb"],
        target=choice,
        values=values,
        repeated=x["duplicate_pixels"],
        same=x["duplicates"],
        clean=x["clean"],
        strict=x["strict"],
        energy=levels["energy"],
        detail=breakdown,
    )


def join(rows, items):
    for x, records, target in zip(rows, votes(items), targets(), strict=True):
        assert (x["question"], x["options"]) == target[:2]
        yield grade(x, records, target[2])


def contrasts():
    for tag in (*PRIMARY, "typed"):
        yield "crossed-" + tag, "ink/crossed", "ink/" + tag
    for tag in OMISSIONS:
        yield tag + "-crossed", "ink/" + tag, "ink/crossed"
    for a in s.ARMS[:-1]:
        for tag in r.PAIR:
            yield "ink-" + a + "/" + tag, key("ink", tag), key(a, tag)
    for a in s.ARMS:
        yield a + "/printed-typed", key(a, "printed"), key(a, "typed")
        for tag in r.PAIR:
            yield a + "/" + tag + "-first", key(a, tag), key(a, "first_" + tag)


def sample(matrix, photos, draws=DRAWS):
    if not photos or len(matrix) != len(photos):
        raise ValueError("Missing image identities")
    ids = {}
    group = [ids.setdefault(a, len(ids)) for a in photos]
    n = len(ids)
    totals = np.zeros((n, matrix.shape[1] + 1), np.float64)
    np.add.at(totals, group, np.column_stack((np.ones(len(photos)), matrix)))
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    parts = []
    for i in range(0, draws, 80):
        size = min(80, draws - i)
        pick = rng.integers(0, n, (size, n))
        bins = pick + np.arange(size)[:, None] * n
        weights = np.bincount(bins.ravel(), minlength=size * n).reshape(size, n)
        sums = weights @ totals
        parts.append(sums[:, 1:] / sums[:, :1])
    return np.percentile(np.concatenate(parts), [2.5, 97.5], axis=0)


def effects(questions):
    terms = ("evidence", "position", "marker", "residual")
    components = np.array([[x["energy"][k] for k in terms] for x in questions])
    totals = components.sum(1)
    ratios = components[totals > 0] / totals[totals > 0, None]
    return dict(
        flat=int((totals == 0).sum()),
        defined=len(ratios),
        averaged_fraction=dict(zip(terms, ratios.mean(0).tolist()))
        if len(ratios)
        else None,
        pooled_fraction=dict(zip(terms, (components.sum(0) / totals.sum()).tolist()))
        if len(ratios)
        else None,
        gap_median=float(np.median([x["detail"]["gap"] for x in questions])),
        remainder_span_median=float(
            np.median([x["detail"]["spread"] for x in questions])
        ),
        stable=sum(x["detail"]["stable"] for x in questions),
    )


def table(questions):
    if not questions:
        return None
    solution = np.array([x["target"] for x in questions])
    ids = [x["rgb"] for x in questions]
    count = len(questions)
    score = {}
    predicted = {}
    summary = {}
    for system, k in READINGS + FREE:
        name = key(system, k)
        y = predicted[name] = np.array([x["values"][name] for x in questions])
        z = score[name] = (y == solution).astype(np.int64)
        summary[name] = dict(
            correct=int(z.sum()),
            accuracy=float(z.mean()),
            miss_rate=float(1 - z.mean()),
            not_a_command=int((y < 0).sum()),
            frequency=[int((y == j).sum()) for j in range(4)],
        )
    pairs = list(contrasts())
    assert len(set(z[0] for z in pairs)) == len(pairs)
    y = np.column_stack([score[a] - score[b] for _, a, b in pairs])
    ci = sample(y, ids)
    intervals = {}
    for i, (k, a, b) in enumerate(pairs):
        x = y[:, i]
        intervals[k] = dict(
            left=a,
            right=b,
            changed=int((predicted[a] != predicted[b]).sum()),
            gain=int((x > 0).sum()),
            loss=int((x < 0).sum()),
            mean=float(x.mean()),
            lower=float(ci[0, i]),
            upper=float(ci[1, i]),
        )
    return dict(
        questions=count,
        photos=len(set(ids)),
        duplicate_pixels=sum(q["repeated"] for q in questions),
        duplicate_options=sum(q["same"] for q in questions),
        metrics=summary,
        contrasts=intervals,
        effects=effects(questions),
    )


def decision(summary):
    tab = summary["contrasts"]
    checks = {k: tab["crossed-" + k]["lower"] > 0 for k in PRIMARY}
    transfer = {k: tab["ink-" + k + "/printed"]["lower"] > 0 for k in s.ARMS[:-1]}
    three = tab["omit3-crossed"]
    shortcut = dict(
        interval=three["lower"] > -0.01,
        change=three["changed"] < 0.05 * summary["questions"],
    )
    return dict(
        conditions=checks,
        transfer_controls=transfer,
        shorter_checks=shortcut,
        crossed=all(checks.values()),
        transfer=all(transfer.values()),
        shorter=all(checks.values()) and all(shortcut.values()),
    )


def main(pin):
    stage = "result"
    start = s.begin(stage)
    rows, arms, closure = verified(pin)
    cases = list(join(rows, arms))
    assert len(cases) == s.N
    sha = c.rows(FILE, cases)
    summary = table(cases)

    def reduced(k):
        subset = [r for r in cases if r[k]]
        return table(subset) if len(subset) != len(cases) else summary

    preflight = Counter(x["target"] for x in cases)
    s.publish(
        stage,
        start,
        closure["bindings"] | c.pins([s.path("sealed"), s.CODE / "assess.py"]),
        sealed=pin,
        ledger=sha,
        full=summary,
        clean=reduced("clean"),
        strict=reduced("strict"),
        duplicate=table([x for x in cases if x["repeated"]]),
        target_histogram=[preflight[j] for j in range(4)],
        decision=decision(summary),
        draws=DRAWS,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
