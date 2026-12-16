"""Sentence-weighted translation quality with whole-article or whole-pair uncertainty."""

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.context_writing import translation as past
from . import capture as c, news
from .capture import NEWS, NEW, e

SEEDS = {NEWS: 602980, **past.SEEDS}
RESULT = e.PUBLIC / "translation"
PRIVATE = e.LOCAL / "translation"
N = 10000


def donors(labels):
    before = {}
    for src, tgt in news.ORDER:
        local = [x for x in labels if x["direction"] == tgt]
        if len({r["doc"] for r in local}) < 2:
            raise ValueError("Need two news documents")
        for j, a in enumerate(local):
            assert a["source"] == src
            for k in range(1, len(local)):
                b = local[(j + k) % len(local)]
                if a["doc"] != b["doc"]:
                    assert a["answer"] != b["answer"] and a["id"] != b["id"]
                    before[a["id"]] = b
                    break
    if len(before) != len(labels):
        raise ValueError("Duplicated prompt or incomplete controls")
    return before


def reference(task, b, queries):
    if task == NEWS:
        info = news.verify(b["news"])
        expected, labels = news.format_rows(read(news.PANEL / "rows.json"))
        assert labels == read(news.PANEL / "answers.json") and expected == queries
        return labels, donors(labels), [None] * len(labels), info
    earlier = c.earlier.report(c.earlier.RESULT, b["earlier"], c.earlier.__file__)
    previous = c.earlier.report(past.result(task), earlier["assessments"][task], past.__file__)
    assert previous["source"] == b["tasks"] and previous["task"] == task
    labels = past.labels_for(task, queries, news.PREVIOUS)
    _, control = past.groups_for(labels, task)
    prior = load_rows(past.material.LOCAL / task / "grades.jsonl.gz", previous["file"])
    return labels, control, prior, previous


def replies(task, queries, reference, arms, cards):
    labels, donor, earlier, _ = reference
    reader = past.redraw.FeedbackPen().readout
    lex = past.grade.gen.tokens.lexicon()
    bank = past.base.banks()["shared"]
    calls = [c.answers(cards[a], task) for a in arms]
    for q, y, old, *seen in zip(queries, labels, earlier, *calls, strict=True):
        uid = y["id"]
        assert q["id"] == uid
        wrong = donor[uid]
        if task == NEWS:
            assert old is None
            row = {k: v for k, v in y.items() if k != "answer"}
            row.update(corpus=NEWS, donor=wrong["id"], outputs={})
        else:
            assert all(old[k] == y[k] for k in ("id", "key", "corpus", "direction"))
            assert old["donor"] == wrong["id"]
            row = dict(old, outputs=dict(old["outputs"]))
        for name, item in zip(arms, seen, strict=True):
            assert item["id"] == uid and name not in row["outputs"]
            answer, inverted, events, ink = past.grade.marks(
                q, item["reply"], reader, bank, lex, enforce=True
            )
            cells = c.external.record.read(c.external.page(q).page, item["reply"]).cells
            assert cells.fingerprint == ink
            period = past.base.physical_loop(cells.cells)
            events.update(
                loop=int(period > 0),
                loop_ended=int(period > 0 and answer["stop"] == "eos" and answer["valid"]),
            )
            row["outputs"][name] = dict(
                answer=answer,
                grades=past.grade.translated(y, answer, wrong),
                events=events,
                ink=ink,
                period=period,
            )
            row["outputs"][name + "_inverse"] = dict(
                answer=inverted, grades=past.grade.translated(y, inverted, wrong)
            )
        yield row


def unit_sums(v, keys):
    addresses = {}
    indices = np.asarray([addresses.setdefault(k, len(addresses)) for k in keys])
    if not len(addresses) or len(v) != len(keys) or indices.ndim != 1:
        raise ValueError("Empty or incomplete sampling units")
    sums = np.zeros((len(addresses), v.shape[1]), dtype=np.float64)
    np.add.at(sums, indices, v)
    return sums, np.bincount(indices).astype(np.float64)


def resample(v, keys, indices):
    """Repeat an article in full. Divide its contribution by sampled sentence count."""
    sums, counts = unit_sums(v, keys)
    n = len(sums)
    if indices.shape[1] != n or indices.min() < 0 or indices.max() >= n:
        raise ValueError("Not a resample of all units")
    replicate = np.empty((len(indices), v.shape[1]), dtype=np.float64)
    for k in range(0, len(indices), 256):
        group = indices[k : k + 256]
        w = np.array([np.bincount(row, minlength=n) for row in group], dtype=np.float64)
        replicate[k : k + len(group)] = (w @ sums) / (w @ counts)[:, None]
    return replicate


def intervals(point, draws, names, tests):
    cols = dict(zip(names, range(len(names)), strict=True))

    def summary(values, center):
        a, b = np.quantile(values, (0.025, 0.975), method="linear")
        return dict(mean=float(center), lo=float(a), hi=float(b))

    return dict(
        value={key: float(point[i]) for key, i in cols.items()},
        ranges={key: summary(draws[:, i], point[i]) for key, i in cols.items()},
        difference={
            name: summary(
                draws[:, cols[NEW]] - draws[:, cols[name]], point[cols[NEW]] - point[cols[name]]
            )
            for name in tests
        },
    )


def estimates(task, rows, trials=N):
    by = defaultdict(list)
    for r in rows:
        by[r["corpus"] + "_" + r["direction"]].append(r)
    if task == NEWS:
        keys = [(NEWS + "_" + k,) for _, k in news.ORDER]
        baseline = ("shared", *c.past.ARMS)
    else:
        corpora = ("opus",) if task == c.past.FRESH else past.grade.source.CORPORA
        keys = [tuple(corpus + "_" + k for k in past.grade.source.LANG) for corpus in corpora]
        baseline = c.past.ARMS if task == c.past.FRESH else ("shared", "address", *c.past.ARMS)
    names = (*baseline, NEW)
    cols = (*names, NEW + "_inverse", *(a + "_mismatch" for a in names))
    tests = (*baseline, NEW + "_mismatch", NEW + "_inverse")
    if set(by) != {k for batch in keys for k in batch}:
        raise ValueError("Incomplete direction set")
    rng = np.random.Generator(np.random.PCG64(SEEDS[task]))
    groups = {}
    parts, draws = [], []
    for batch in keys:
        ids = None
        for k in batch:
            local = by[k]
            family = [x["doc" if task == NEWS else "key"] for x in local]
            if ids is None:
                ids = family
                n = len(set(ids))
                if task != NEWS and n != len(local):
                    raise ValueError("Repeated sentence pair")
                picked = rng.integers(n, size=(trials, n))
            if ids != family:
                raise ValueError("Mismatched directions for a pair")
            values = np.array(
                [
                    [r["outputs"][a]["grades"]["ended_chrf"] for a in (*names, NEW + "_inverse")]
                    + [r["outputs"][a]["grades"]["ended_wrong"] for a in names]
                    for r in local
                ],
                dtype=np.float64,
            )
            assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1.0 + 1.0e-12
            mu = values.mean(axis=0)
            boot = resample(values, family, picked)
            groups[k] = dict(
                units=n, **past.base.group_summary(local), **intervals(mu, boot, cols, tests)
            )
            parts.append(mu)
            draws.append(boot)
    return dict(
        seed=SEEDS[task],
        trials=trials,
        groups=groups,
        macro=intervals(np.mean(parts, axis=0), np.mean(draws, axis=0), cols, tests),
    )


def assess(task, stats, eligible):
    views = stats["groups"]
    terms = {}
    for k, group in views.items():
        delta = group["difference"]
        earlier = task not in (NEWS, c.past.FRESH)
        terms[k] = dict(
            response=delta[NEW + "_mismatch"]["lo"] > 0.0,
            stops=10 * group["arms"][NEW]["scores"]["ended"] >= 9 * group["n"],
            context=delta["context"]["lo"] > -0.02,
            teacher=delta["shared"]["lo"] > -0.02 if earlier or task == NEWS else None,
            address=delta["address"]["lo"] > -0.02 if earlier else None,
        )
    if task == NEWS:
        macro = {k: stats["macro"]["difference"][k]["lo"] > 0 for k in c.past.ARMS}
        success = (
            eligible
            and all(macro.values())
            and all(r["response"] and r["stops"] for r in terms.values())
        )
        preservation = success and all(r["teacher"] for r in terms.values())
        return dict(
            eligible=eligible, requirements=terms, gains=macro, gain=success, preservation=preservation
        )
    retains = all(r["context"] and r["stops"] for r in terms.values())
    preserves = all(all(v is not False for v in r.values()) for r in terms.values())
    return dict(
        requirements=terms, retains=retains, preservation=preserves if task != c.past.FRESH else None
    )


def evaluate(task, pin):
    if task not in SEEDS:
        raise ValueError("Invalid translation task")
    start = perf_counter()
    root = c.src.bounds(8, False)
    out = RESULT / (task + ".json")
    ledger = PRIVATE / (task + ".jsonl.gz")
    if out.exists() or ledger.exists():
        raise FileExistsError("Already graded")
    b, cards = c.closed(pin)
    queries = c.groups(task, b)[task]
    reference_data = reference(task, b, queries)
    control = reference_data[-1]
    eligible = control["qualified"] if task == NEWS else True
    names = c.ARMS if task == NEWS else (NEW,)
    mark = save_rows(ledger, replies(task, queries, reference_data, names, cards))
    records = list(load_rows(ledger, mark))
    assert len(records) == len(queries)
    stats = estimates(task, records)
    if task != NEWS:
        # Original groups are unchanged. Compare all earlier direct readouts,
        # including failures and alternate inversions.
        assert len(records) == control["n"]
        for k, v in control["groups"].items():
            group = stats["groups"][k]
            assert group["n"] == v["n"]
            assert all(group["arms"][a] == s for a, s in v["arms"].items())
    else:
        for direction, group in control["choice"].items():
            observed = stats["groups"][NEWS + "_" + group["target"]]
            assert group["selected"] == observed["n"] and group["documents"] == observed["units"]
    decision = assess(task, stats, eligible)
    cost = c.src.receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        out,
        dict(
            freeze=pin,
            code=sha(__file__),
            ledger=mark,
            n=len(records),
            task=task,
            **stats,
            decision=decision,
            cost=cost,
        ),
    )
    print("terminal", sha(out), task, stats["macro"]["value"][NEW], flush=True)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
