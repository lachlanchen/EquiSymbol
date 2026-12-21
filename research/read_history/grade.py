"""Compare only the ordering decision. Credit complete physical sequences."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.script_history import pages
from research.pictured_catalogue.assess import reference
from research.surprising_ink import emit as original, score_subjects
from . import study as s
from .study import c, t

SEED = 1200448
R = 10000
STRATA = ("en-start", "en-end", "zh-start", "zh-end")
PAIRS = (("cross", "local"), ("cross", "single"), ("single", "local"))


def examples(name, book, info):
    if name == "previous":
        p = "references.jsonl.gz"
        for q in c.consume(original.ORIGINAL / p, info["files"][p]):
            yield q, reference(q, book) if q["present"] else []
    else:
        for _, _, q in s.public(book):
            page = book.lookup(q["title"])
            table, _ = t.v.volume.table(book, page)
            order = pages.positions(table)
            assert len(order) >= 3
            target = [table.rows[i - 1].ink.digest for i in order]
            yield q | dict(captioned=s.ink.visual_hash(table.render()[0])), target


def score(x, q, target):
    order = x["order"]
    assert x["id"] == q["id"]
    if (
        s.ink.visual_hash(
            s.ink.snapshot(q["wording"], serif=q["serif"], damage=q["damage"])
        )
        != x["rgb"]
    ):
        raise ArithmeticError("Different question")
    subject = x["name"] == q["title"]
    full = q["present"]
    alternatives = [point["difference"] < 0 for point in order["trials"]]
    row = {k: q[k] for k in ("id", "ordinal", "language", "reverse", "form", "present")}
    row.update(
        group=q["language"] + ("-end" if q["reverse"] else "-start"),
        crossed_votes=sum(alternatives),
        subject=subject,
        mixed=0 < sum(alternatives) < 4,
        signs=alternatives,
    )
    expected = target[::-1] if q["reverse"] else target
    for k in s.METHODS:
        reverse = x["methods"][k]
        page = x["pages"][int(reverse)]
        assert page["name"] == x["name"]
        reply = page["reply"]
        offered = bool(reply and reply["marks"])
        if subject:
            assert page["status"] == ("opened" if full else "missing")
            if full:
                assert reply["sheet"] == q["captioned"]
        good = bool(
            full
            and subject
            and offered
            and reply["marks"] == expected
            and reply["stop"] == "stop"
        )
        right = reverse == q["reverse"]
        row[k] = dict(
            complete=good,
            direction=right,
            heading=subject,
            available=full,
            readable=full and subject,
            order_missed=full and subject and not right,
            other_missed=full and subject and right and not good,
            missing=not full,
            named_missing=not full
            and subject
            and not offered
            and page["status"] == "missing",
            false_picture=not full and offered,
            reverse=reverse,
        )
    return row


def rows(name, record, run, info):
    bank = {row["id"]: row for row in s.outputs(name, record)}
    assert len(bank) == s.SAMPLES[name]
    with s.edition(name) as book:
        values = [score(bank.pop(q["id"]), q, y) for q, y in examples(name, book, info)]
    assert not bank
    if name == "previous":
        prior = score_subjects.checks(run, info, original.ORIGINAL, "fresh")
        checks = {x["id"]: x for x in prior}
        for x in values:
            old = checks.pop(x["id"])
            assert old["direction"] == x["local"]["direction"]
            selected = old["actions"]["meaning"]
            assert x["subject"] == selected["subject"]
            for k in ("available", "complete", "named_missing", "false_picture"):
                assert x["local"][k] == selected[k]
        assert not checks
    return values


def paired(items, unit, seed):
    partition = defaultdict(list)
    for x in items:
        partition[x[unit]].append(x)
    data = np.asarray(
        [
            [len(v)] + [sum(y[k]["complete"] for y in v) for k in s.METHODS]
            for _, v in sorted(partition.items())
        ],
        dtype=np.int64,
    )
    n = len(data)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(n, size=(R, n))
    summed = data[draws].sum(1)
    out = {}
    for k, other in PAIRS:
        a, b = [s.METHODS.index(step) + 1 for step in (k, other)]
        gain = sum(y[k]["complete"] and not y[other]["complete"] for y in items)
        loss = sum(y[other]["complete"] and not y[k]["complete"] for y in items)
        delta = (summed[:, a] - summed[:, b]) / summed[:, 0]
        low, high = np.percentile(delta, [2.5, 97.5])
        out[k + "-" + other] = dict(
            gain=gain,
            loss=loss,
            difference=(gain - loss) / len(items),
            low=float(low),
            high=float(high),
        )
    return dict(
        comparisons=out,
        units=n,
        seed=seed,
        draws=R,
        draws_sha256=c.digest(draws.astype("<i8").tobytes()),
    )


def group(data):
    totals = dict(n=len(data), mixed=sum(x["mixed"] for x in data))
    for k in s.METHODS:
        count = Counter()
        for x in data:
            count.update(x[k])
        totals[k] = dict(count)
    return totals


def decisions(items, seed):
    full = [x for x in items if x["present"]]
    cores = defaultdict(list)
    for x in full:
        cores[x["ordinal"]].append(x)
    assert all(sorted(r["group"] for r in v) == sorted(STRATA) for v in cores.values())
    paired_counts = {key: paired(full, key, seed) for key in ("ordinal", "form")}
    blocks = {key: group([x for x in items if x["group"] == key]) for key in STRATA}
    constant = all(
        len({x[k][metric] for k in s.METHODS}) == 1
        for x in items
        for metric in ("heading", "named_missing", "false_picture")
    )

    def check(ref):
        good = all(
            r["comparisons"]["cross-" + ref]["low"] > 0 for r in paired_counts.values()
        )
        stable = all(
            z["cross"]["complete"] >= z[ref]["complete"] for z in blocks.values()
        )
        return dict(
            strict=good,
            stable=stable,
            retained=constant,
            passed=good and stable and constant,
        )

    return dict(
        all=group(items),
        in_book=group(full),
        split=blocks,
        unanimous_wrong=sum(
            len(set(x["signs"])) == 1 and x["signs"][0] != x["reverse"] for x in items
        ),
        label_split=sum(
            (x["signs"][0] != x["signs"][1]) + (x["signs"][2] != x["signs"][3])
            for x in items
        ),
        line_split=sum(
            (x["signs"][0] != x["signs"][2]) + (x["signs"][1] != x["signs"][3])
            for x in items
        ),
        all_four={
            k: sum(all(t[k]["complete"] for t in v) for v in cores.values())
            for k in s.METHODS
        },
        paired=paired_counts,
        vs_local=check("local"),
        vs_single=check("single"),
    )


def closure(pin):
    x, b = s.load("seal", pin)
    assert x["passed"]
    run, b1 = s.load("emit", x["emit"])
    assert x["source"] == run["source"] and b1.items() <= b.items()
    src, prior, info, _, _ = s.preceding()
    assert src.items() <= b.items()
    return x, b, run, prior, info


def main(pin):
    now = s.start("grade")
    seal, b, run, prior, info = closure(pin)
    result = {}
    files = {}
    for j, name in enumerate(s.SAMPLES):
        ledger = rows(name, run, prior, info)
        result[name] = decisions(ledger, SEED + j)
        file = name + "-grade.jsonl.gz"
        files[file] = c.rows(s.W / file, ledger)
    b |= c.pins(
        [
            s.prior.P / "score_subjects.py",
            "research/pictured_catalogue/assess.py",
            "research/script_history/pages.py",
        ]
    )
    s.finish(
        "grade",
        now,
        b,
        seal=pin,
        emit=seal["emit"],
        files=files,
        results=result,
        recommend=all(x["vs_local"]["passed"] for x in result.values()),
        crossing=all(x["vs_single"]["strict"] for x in result.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
