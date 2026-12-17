"""Sentence-weighted translation quality with whole-article or whole-pair uncertainty."""

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.context_writing import translation as past
from . import capture as c, news
from .capture import NEWS, REPEAT, NEW, e
from research.folded_writing import translation as earlier
from research.folded_writing.translation import donors, resample
from research.context_writing.ending import summarize as stopping

SEEDS = {NEWS: 602990, **earlier.SEEDS}
RESULT = e.PUBLIC / "translation"
PRIVATE = e.LOCAL / "translation"
N = 10000


def reference(task, b, queries):
    if task == NEWS:
        info = news.verify(b["news"])
        expected, labels = news.format_rows(read(news.PANEL / "rows.json"))
        assert labels == read(news.PANEL / "answers.json") and expected == queries
        return labels, donors(labels), [None] * len(labels), info
    decision = c.earlier.report(c.first.PUBLIC, b["decision"], c.first.__file__)
    original = c.earlier.report(
        earlier.RESULT / (task + ".json"), decision["assessments"][task], earlier.__file__
    )
    assert original["freeze"] == b["before"] and original["task"] == task
    ledger = load_rows(earlier.PRIVATE / (task + ".jsonl.gz"), original["ledger"])
    fold = read(c.first.c.FREEZE)["binding"]
    labels, wrong, _, _ = earlier.reference(task, fold, queries)
    return labels, wrong, ledger, original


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
            assert all(
                old[k] == y[k]
                for k in (
                    ("id", "key", "doc", "segment", "direction", "source")
                    if task == REPEAT
                    else ("id", "key", "corpus", "direction")
                )
            )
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
    if task in (NEWS, REPEAT):
        keys = [(task + "_" + k,) for _, k in news.ORDER]
        baseline = ("shared", "folded")
    else:
        corpora = ("opus",) if task == c.past.FRESH else past.grade.source.CORPORA
        keys = [tuple(corpus + "_" + k for k in past.grade.source.LANG) for corpus in corpora]
        baseline = ("folded",) if task == c.past.FRESH else ("shared", "folded")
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
            family = [x["doc" if task in (NEWS, REPEAT) else "key"] for x in local]
            if ids is None:
                ids = family
                n = len(set(ids))
                if task not in (NEWS, REPEAT) and n != len(local):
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
                units=n,
                **past.base.group_summary(local),
                **intervals(mu, boot, cols, tests),
                endings={other: stopping(local, NEW, other) for other in baseline},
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
    tests = {}
    for key, block in stats["groups"].items():
        delta = block["difference"]
        tests[key] = dict(
            stops=10 * block["arms"][NEW]["scores"]["ended"] >= 9 * block["n"],
            source=delta[NEW + "_mismatch"]["lo"] > 0,
            folded=delta["folded"]["lo"] > -0.02,
            shared=None if task == c.past.FRESH else delta["shared"]["lo"] > -0.02,
        )
    stops = all(t["stops"] for t in tests.values())
    preserves = all(t["shared"] for t in tests.values()) if task != c.past.FRESH else None
    if task == NEWS:
        gain = (
            eligible
            and stops
            and stats["macro"]["difference"]["folded"]["lo"] > 0
            and all(t["source"] for t in tests.values())
        )
        return dict(eligible=eligible, requirements=tests, gain=gain, preservation=gain and preserves)
    return dict(
        requirements=tests,
        retains=stops and all(t["folded"] for t in tests.values()),
        preservation=preserves,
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
