"""Evaluate marks and labels on the addressed page, then resample adjacent pairs."""

from collections import Counter, defaultdict
import sys

import numpy as np

from research.book_history import directory, score as old, emit as previous
from . import study as s
from .study import c, h

SCOPES = ("both_all", "own_all")
COMPARE = (("marginal", "fixed"),) + tuple(
    (k, r) for k in s.NEW for r in ("single", "pair")
)
GROUPS = ("direct", "zh", "en", "isolated", "reversal")


def signals(pin):
    freeze = s.read("freeze", pin)
    assert freeze["verified"]
    out = s.read("emit", freeze["emit"])
    calls = {(x["i"], x["name"]): x for x in c.consume(s.ROWS, out["records"])}
    assert len(calls) == 1920
    release = h.read("result", s.PRIOR["result"])
    check = h.read("recount", s.PRIOR["recount"])
    assert check["result"] == s.PRIOR["result"] and check["verified"]
    baseline = list(c.consume(h.W / old.FILE, release["files"][old.FILE]))
    earlier = h.read("emit", s.PRIOR["emit"])
    pictures = list(c.consume(h.W / previous.LEDGER, earlier["files"][previous.LEDGER]))
    _, index = directory.get(s.PRIOR["directory"])
    actual, queries = old.references(s.PRIOR["review"])
    group = {}
    for edition in h.BOOKS:
        pool = [v for v in actual if v["eligible"] and v["book"] == edition]
        assert len(pool) == 48
        group.update({row["ordinal"]: j // 2 for j, row in enumerate(pool)})
    for i, (query, before, parent) in enumerate(
        zip(queries, baseline, pictures, strict=True)
    ):
        assert i == before["i"] == parent["i"]
        target = actual[query["target"]]
        edition = target["book"]
        assert edition == query["edition"] == before["edition"]
        pair = group[target["ordinal"]]
        if query["kind"] == "pair":
            assert pair == query["pair"]
        expected = (edition, target["page"])
        truth = old.measurable(index, expected, target)
        assert truth == before["observed"]
        rows = {}
        for k in s.MODELS:
            a = calls[i, k] if k in s.NEW else parent["responses"][k]
            nomination = a["question"]["nominated"]
            assert (
                a["question"]["rgb"] == parent["responses"]["parent"]["question"]["rgb"]
            )
            scores = {}
            for scope in SCOPES:
                select = a["selections"][scope]
                x = select["answer"]
                right = x is not None and (x["edition"], x["page"]) == expected
                complete = right and truth["geometry"]
                flags = dict(
                    issued=x is not None,
                    pointer=nomination == target["head"],
                    page=right,
                    complete=complete,
                    caption=complete and truth["captions"],
                )
                if k not in s.NEW:
                    for name, v in flags.items():
                        earlier = before[k] if name == "pointer" else before[k][scope]
                        assert v == earlier[name]
                scores[scope] = flags
            rows[k] = scores
        yield dict(
            i=i,
            edition=edition,
            pair=pair,
            subject=query["target"],
            kind=query["kind"],
            language=query["language"],
            face=query["print"],
            values=rows,
        )


def subset(r, key):
    if key == "reversal":
        return r["kind"] == "pair"
    if r["kind"] != "direct":
        return False
    lang = r["language"]
    if key == "direct":
        return lang in ("zh", "en")
    return lang == ("glyph" if key == "isolated" else key)


def assignments(rows, scope, key):
    eligible = [r for r in rows if subset(r, key)]
    blocks = defaultdict(list)
    for r in eligible:
        blocks[r["edition"], r["pair"]].append(r)
    stats = {}
    for a in s.MODELS:
        by = Counter()
        for r in eligible:
            by.update(r["values"][a][scope])
        stats[a] = dict(requests=len(eligible), **by)
    result = []
    for book in h.BOOKS:
        for i in range(24):
            g = blocks[book, i]
            assert len(g) == (8 if key in ("direct", "reversal") else 4)
            flags = np.array(
                [[v["values"][a][scope]["complete"] for v in g] for a in s.MODELS]
            )
            if key == "reversal":
                pair = []
                for lang in ("zh", "en"):
                    side = [j for j, x in enumerate(g) if x["language"] == lang]
                    assert (
                        len(side) == 4
                        and len({(g[j]["face"], g[j]["subject"]) for j in side}) == 4
                    )
                    pair.append(flags[:, side].all(1))
                flags = np.stack(pair, axis=1)
            result.append(flags)
    assert len(blocks) == 48
    return stats, np.stack(result).transpose(1, 0, 2).astype(np.int16)


def contrast(p, q, draws):
    assert p.shape == q.shape and p.shape[0] == 48
    delta = p - q
    counts = delta.sum(axis=1)[draws].sum(axis=1)
    return dict(
        gain=int((delta == 1).sum()),
        loss=int((delta == -1).sum()),
        points=float(100 * delta.mean()),
        ci=np.quantile(100 * counts / delta.size, [0.025, 0.975]).tolist(),
    )


def choose(table):
    main = table["both_all"]
    advantage = main["direct"]["differences"]["marginal_fixed"]["ci"][0] > 0
    gates = {}
    for k in s.NEW:

        def test(g, base):
            return main[g]["differences"][k + "_" + base]["ci"][0]

        gates[k] = dict(
            coverage=main["direct"]["correct"][k] >= 288,
            gain=test("direct", "single") > 0,
            en=test("en", "single") > -5,
            zh=test("zh", "single") > -5,
            isolated=test("isolated", "single") > -5,
            reversal=test("reversal", "pair") > -5,
        )
    eligible = [k for k in s.NEW if all(gates[k].values())]
    if len(eligible) == 2:
        preferred = "marginal" if advantage else "fixed"
    else:
        preferred = eligible[0] if eligible else "single"
    return dict(gates=gates, eligible=eligible, advantage=advantage, selected=preferred)


def evaluate(rows):
    assert len(rows) == 960
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = np.column_stack([rng.integers(j, j + 24, (10000, 24)) for j in (0, 24)])
    table = {}
    for scope in SCOPES:
        groups = {}
        for key in GROUPS:
            count, yes = assignments(rows, scope, key)
            sign = dict(zip(s.MODELS, yes, strict=True))
            groups[key] = dict(
                n=yes[0].size,
                details=count,
                correct={k: int(x.sum()) for k, x in sign.items()},
                books={
                    book: {
                        k: int(x[24 * j : 24 * (j + 1)].sum()) for k, x in sign.items()
                    }
                    for j, book in enumerate(h.BOOKS)
                },
                differences={
                    a + "_" + b: contrast(sign[a], sign[b], draws) for a, b in COMPARE
                },
            )
        table[scope] = groups
    assert table["own_all"]["direct"]["correct"]["single"] == 283
    assert table["both_all"]["direct"]["correct"]["single"] == 276
    return table, choose(table)


def main(pin):
    t, b = s.start(
        "result",
        s.file("freeze"),
        s.file("emit"),
        s.R / "grade.py",
        h.R / "score.py",
        h.R / "turns.py",
        h.path("result"),
        h.path("emit"),
        h.path("recount"),
    )
    rows = list(signals(pin))
    table, decision = evaluate(rows)
    s.end(
        "result",
        t,
        b,
        freeze=pin,
        seed=s.SEED,
        draws=10000,
        answers=c.rows(s.GRADES, rows),
        estimates=table,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
