"""Check raw glyph decisions again and independently recount addresses, paired outcomes and intervals."""

from ast import literal_eval
from collections import defaultdict
from math import isclose
from statistics import fmean
import sys
import numpy as np

from research.long_documents.check import strict, book
from . import study as u, score, seal, rank, write
from .study import c, d

STAGE = "check"


def ratings(visible, choices, keys):
    rows = []
    for card in visible:
        row = card["row"]
        given = keys[row]
        left, right = sorted(set(literal_eval(given["evidence_pages"])))
        n = card["count"]
        ok = 0 < left < right <= n
        wanted = {}
        for kind, ranked in choices[row]["order"].items():
            a, b = ranked["two"]
            wanted[kind + "_one"] = [a]
            wanted[kind + "_two"] = sorted((a, b))
            wanted[kind + "_pair"] = ranked["pair"]["numbers"]
        if ok:

            def other(i, keep):
                for j in (*range(i + 1, n + 1), *range(1, i)):
                    if j != keep:
                        return j
                return keep

            wanted.update(
                both=[left, right],
                left=[left],
                right=[right],
                replace_first=[other(left, right), right],
                replace_second=[left, other(right, left)],
            )
        assert {k: v["numbers"] for k, v in card["arms"].items()} == wanted
        item = {}
        for k in u.ALL:
            indices = wanted.get(k, ())
            pred = card["arms"][k]["reply"] if k in card["arms"] else None
            stop = bool(pred and pred["valid"] and pred["stop"] in ("stop", "close"))

            def hit(norm):
                return bool(
                    ok
                    and stop
                    and norm(pred["text"])
                    and norm(pred["text"]) == norm(given["answer"])
                )

            exact = hit(strict)
            broad = hit(book)
            both = ok and left in indices and right in indices
            item[k] = dict(
                any=ok and (left in indices or right in indices),
                both=both,
                answer=exact,
                joint=exact and both,
                book_answer=broad,
                book_joint=broad and both,
                complete=stop,
            )
        rows.append(dict(group=card["group"], row=row, valid=ok, arms=item))
    return rows


def audit(rows, report):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    n = len(groups)
    assert n == report["documents"] and n == len({r["group"] for r in rows})
    values = {}
    for arm in u.ALL:
        for kind in score.NAMES:

            def val(r):
                return r["arms"][arm][kind]

            observed = np.array([fmean(map(val, groups[k])) for k in sorted(groups)])
            assert abs(fmean(observed) - report["mean"][arm][kind]) < 1e-13
            assert sum(map(val, rows)) == report["totals"][arm][kind]
            assert (
                sum(map(val, filter(lambda r: r["valid"], rows)))
                == report["valid_only"][arm][kind]
            )
            values[arm, kind] = observed
    draws = np.random.default_rng(512290).integers(n, size=(10000, n))
    weights = np.stack([np.bincount(v, minlength=n) for v in draws]) / n
    checked = 0
    for a, b in score.CHECKS:
        for k in score.NAMES:
            signed = [int(r["arms"][a][k]) - int(r["arms"][b][k]) for r in rows]
            diff = values[a, k] - values[b, k]
            rec = report["contrasts"][f"{a}-{b}"][k]
            assert isclose(fmean(diff), rec["change"], abs_tol=1e-13)
            samples = np.sort(weights @ diff)
            bands = []
            for cut in (0.025, 0.975):
                j = cut * 9999
                f = int(j)
                bands.append(samples[f] + (j - f) * (samples[f + 1] - samples[f]))
            assert np.allclose(bands, rec["ci"], rtol=0, atol=2e-13)
            assert signed.count(1) == rec["wins"] and signed.count(-1) == rec["losses"]
            checked += 1
    for k, v in report["diagnosis"].items():
        tally = [
            tuple(
                j
                for j in ("left", "right", "replace_first", "replace_second")
                if r["arms"][j][k]
            )
            for r in rows
            if r["arms"]["both"][k]
        ]
        assert v == dict(
            neither_single=sum(all("replace" in s for s in t) for t in tally),
            neither_replacement=sum(not any("replace" in s for s in t) for t in tally),
            none_of_four=tally.count(()),
        )
    return checked


def main(pin):
    tick, bind = u.begin(
        STAGE,
        u.R / "check.py",
        u.R / "score.py",
        u.R / "seal.py",
        u.path("result"),
        u.path("seal"),
        u.path("write"),
        d.R / "check.py",
        *write.FILES,
    )
    report = u.read("result", pin)
    closed = u.read("seal", report["seal"])
    released = u.read("write", closed["write"])
    assert released["rank"] == closed["rank"]
    ordered = u.read("rank", released["rank"])
    replayed, totals = seal.replay(released)
    assert replayed == u.rows(closed, seal.ROWS) and all(
        closed[k] == v for k, v in totals.items()
    )
    choices = {r["row"]: r for r in u.rows(ordered, rank.ORDERS)}
    actual = ratings(replayed, choices, c.read(d.V2_FILE, d.V2))
    assert actual == u.rows(report, score.ROWS)
    checked = audit(actual, report)
    u.publish(
        STAGE,
        tick,
        bind,
        result=pin,
        intervals=checked,
        questions=len(actual),
        **totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
