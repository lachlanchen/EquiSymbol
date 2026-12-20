"""Sentence scores and paired document inference for five pictured translators."""

from collections import defaultdict
from time import perf_counter
import sys

import numpy as np

from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.tied_writing import translation as past
from . import capture as c, news
from .capture import TASK, NEW, ARMS

PUBLIC = c.data.HERE / "translation"
PRIVATE = c.data.PRIVATE / "translation"
SEEDS = {TASK: 603521, **past.SEEDS}
NEWS = (TASK, past.NEWS, past.REPEAT)
REPEATS = 10_000
CHECK = (
    __file__,
    past.__file__,
    past.earlier.__file__,
    past.past.__file__,
    past.past.grade.__file__,
    past.past.base.__file__,
)


def reference(task, b, queries):
    if task == TASK:
        info = news.verify(b["news"])
        expected, answers = news.format_rows(read(news.PANEL / "rows.json"))
        assert expected == queries and answers == read(news.PANEL / "answers.json")
        wrong = past.donors(answers)
        answers = [dict(y, corpus=task) for y in answers]
        empty = [
            dict(
                {k: v for k, v in y.items() if k != "answer"},
                donor=wrong[y["id"]]["id"],
                outputs={},
            )
            for y in answers
        ]
        return (answers, wrong, empty, info), None
    previous = read(c.e.BASE_DECISION)
    earlier = c.original.earlier.report(
        past.RESULT / (task + ".json"), previous["assessments"][task], past.__file__
    )
    assert earlier["freeze"] == b["earlier"] and earlier["task"] == task
    if task in NEWS:
        edition = news.old if task == past.NEWS else past.earlier.news
        panel = b["old"]["news"] if task == past.NEWS else news.old.PREVIOUS
        entry = edition.verify(panel)
        x, y = edition.format_rows(read(edition.PANEL / "rows.json"))
        assert x == queries and y == read(edition.PANEL / "answers.json")
        assert entry["count"] == earlier["n"] == len(y)
        wrong = past.donors(y)
    else:
        y, wrong, _, _ = past.reference(task, b["old"], queries)
    ledger = load_rows(past.PRIVATE / (task + ".jsonl.gz"), earlier["ledger"])
    # Each older answer has already been transcribed and graded. Merge its exact
    # fields with only the three new transcriptions.
    return (y, wrong, ledger, earlier), earlier


def responses(task, queries, ref, cards):
    arms = ARMS if task == TASK else NEW
    if task != past.NEWS:
        yield from past.replies(task, queries, ref, arms, cards)
        return
    # The original WMT20 procedure expects an empty result for each request.
    y, wrong, ledger, prior = ref
    new = past.replies(task, queries, (y, wrong, [None] * len(y), prior), arms, cards)
    for old, row in zip(ledger, new, strict=True):
        assert {k: v for k, v in old.items() if k != "outputs"} == {
            k: v for k, v in row.items() if k != "outputs"
        }
        assert set(old["outputs"]).isdisjoint(row["outputs"])
        yield dict(old, outputs={**old["outputs"], **row["outputs"]})


def names(task):
    if task not in SEEDS:
        raise ValueError("Unknown translation set")
    return ARMS if task != c.past.FRESH else ("tied", *NEW)


def tests(task):
    arms = names(task)
    for i, a in enumerate(arms):
        for other in arms[:i]:
            yield a, other
        yield a, a + "_mismatch"
        if a in NEW:
            yield a, a + "_inverse"


def intervals(task, point, draws, cols):
    idx = dict(zip(cols, range(len(cols)), strict=True))

    def limits(z, mu):
        lo, hi = np.quantile(z, [0.025, 0.975], method="linear")
        return dict(mean=float(mu), lo=float(lo), hi=float(hi))

    return dict(
        ranges={a: limits(draws[:, i], point[i]) for a, i in idx.items()},
        difference={
            a + "/" + b: limits(
                draws[:, idx[a]] - draws[:, idx[b]], point[idx[a]] - point[idx[b]]
            )
            for a, b in tests(task)
        },
    )


def estimates(task, rows, repeats=REPEATS):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated response")
    by = defaultdict(list)
    for row in rows:
        by[row["corpus"] + "_" + row["direction"]].append(row)
    if task in NEWS:
        parts = [(task + "_" + name,) for _, name in news.ORDER]
    else:
        corpora = ("opus",) if task == c.past.FRESH else past.past.grade.source.CORPORA
        parts = [
            tuple(source + "_" + k for k in past.past.grade.source.LANG)
            for source in corpora
        ]
    if set(by) != {k for part in parts for k in part}:
        raise ValueError("Missing or extra direction")
    arms = names(task)
    with_inverse = (*arms, *(a + "_inverse" for a in NEW))
    columns = (*with_inverse, *(a + "_mismatch" for a in arms))
    rng = np.random.Generator(np.random.PCG64(SEEDS[task]))
    means = []
    draws = []
    groups = {}
    for part in parts:
        pair = None
        for key in part:
            local = by[key]
            units = [r["doc" if task in NEWS else "key"] for r in local]
            if pair is None:
                pair = units
                n = len(set(units))
                if task not in NEWS and n != len(units):
                    raise ValueError("Overcounted pair")
                picked = rng.integers(n, size=(repeats, n))
            if units != pair:
                raise ValueError("Different directions on unmatched pairs")
            a = np.array(
                [
                    [r["outputs"][m]["grades"]["ended_chrf"] for m in with_inverse]
                    + [r["outputs"][m]["grades"]["ended_wrong"] for m in arms]
                    for r in local
                ],
                dtype="f8",
            )
            if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 + 1e-12:
                raise ValueError("Impossible sentence score")
            mu = a.mean(0)
            boot = past.resample(a, units, picked)
            groups[key] = dict(
                units=n,
                **past.past.base.group_summary(local),
                **intervals(task, mu, boot, columns),
                endings={
                    p + "/" + q: past.stopping(local, p, q)
                    for p, q in tests(task)
                    if p in NEW and q in arms
                },
            )
            means.append(mu)
            draws.append(boot)
    return dict(
        seed=SEEDS[task],
        repeats=repeats,
        groups=groups,
        macro=intervals(task, np.mean(means, axis=0), np.mean(draws, axis=0), columns),
    )


def assess(task, stats, qualified):
    answer = {}
    groups = stats["groups"]
    for i, a in enumerate(NEW):
        stable = {}
        for other in names(task)[: names(task).index(a)]:
            pair = a + "/" + other
            delta = stats["macro"]["difference"][pair]
            rules = {}
            for code, g in groups.items():
                change = g["difference"][pair]
                rules[code] = dict(
                    ends=10 * g["arms"][a]["scores"]["ended"] >= 9 * g["n"],
                    source=g["difference"][a + "/" + a + "_mismatch"]["lo"] > 0,
                    maintains_direction=change["mean"] >= 0,
                    retains=change["lo"] > -0.02,
                )
            enough = all(x["ends"] for x in rules.values())
            item = dict(
                conditions=rules,
                retention=enough and all(x["retains"] for x in rules.values()),
            )
            if task == TASK:
                item.update(
                    gain=qualified
                    and enough
                    and delta["lo"] > 0
                    and all(
                        x["source"] and x["maintains_direction"] for x in rules.values()
                    )
                )
            stable[other] = item
        assert len(stable) == len(names(task)) - len(NEW) + i
        answer[a] = stable
    if task == TASK:
        return dict(
            arms=answer,
            qualified=qualified,
            signed_order=answer["order"]["mean"]["gain"]
            and answer["order"]["practice"]["gain"],
            content=answer["mean"]["practice"]["gain"],
        )
    return dict(arms=answer)


def earlier_unchanged(task, stats, original):
    assert task != TASK and stats["seed"] == original["seed"]
    assert stats["repeats"] == original["trials"]
    assert set(stats["groups"]) == set(original["groups"])
    for k, old in original["groups"].items():
        current = stats["groups"][k]
        assert all(current[j] == old[j] for j in ("n", "units"))
        assert all(current["arms"][a] == v for a, v in old["arms"].items())
        for method in names(task):
            if method in NEW:
                continue
            for tag in (method, method + "_mismatch"):
                for stat in ("mean", "lo", "hi"):
                    assert (
                        abs(old["ranges"][tag][stat] - current["ranges"][tag][stat])
                        < 1e-12
                    )


def scripts():
    from pathlib import Path

    return {str(Path(k).resolve().relative_to(Path.cwd())): sha(k) for k in CHECK}


def evaluate(task, pin):
    if task not in SEEDS:
        raise ValueError(task)
    t = perf_counter()
    owner = c.src.bounds(8, False)
    out = PUBLIC / (task + ".json")
    ledger = PRIVATE / (task + ".jsonl.gz")
    if out.exists() or ledger.exists():
        raise FileExistsError("Keep original assessment")
    b, cards = c.closed(pin)
    queries = c.groups(task, b)[task]
    refs, prev = reference(task, b, queries)
    mark = save_rows(ledger, responses(task, queries, refs, cards))
    rows = list(load_rows(ledger, mark))
    assert len(rows) == len(queries)
    stats = estimates(task, rows)
    qualified = True
    if task == TASK:
        info = refs[-1]
        qualified = info["qualified"]
        for k, v in info["choice"].items():
            group = stats["groups"][task + "_" + v["target"]]
            assert v["documents"] == group["units"] and v["selected"] == group["n"]
            assert v["target"] != k
    else:
        assert len(queries) == prev["n"]
        earlier_unchanged(task, stats, prev)
    decision = assess(task, stats, qualified)
    cost = c.src.receipt(owner, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        out,
        dict(
            freeze=pin,
            code=sha(__file__),
            dependencies=scripts(),
            task=task,
            n=len(queries),
            ledger=mark,
            **stats,
            decision=decision,
            cost=cost,
        ),
    )
    print(
        "terminal",
        sha(out),
        task,
        {
            k: round(v["mean"], 6)
            for k, v in stats["macro"]["ranges"].items()
            if k in ARMS
        },
        flush=True,
    )


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
