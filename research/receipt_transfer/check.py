"""Independently compare every field, site, literal and resampled decision."""

from collections import defaultdict
from math import isclose
import sys
import numpy as np

from . import study as s, contract as l, emit, seal, grade
from .study import c


def matched(i, boxes, truth):
    if not i:
        return False
    x, y, r, d = boxes[i - 1]
    for a, b, u, v in truth:
        x1, x2 = max(a, x), min(u, r)
        y1, y2 = max(b, y), min(v, d)
        if (
            x1 < x2
            and y1 < y2
            and 3 * (x2 - x1) * (y2 - y1) >= (u - a) * (v - b) + (r - x) * (d - y)
        ):
            return True
    return False


def read(r, field, sites, truth, key):
    decision = 1 + max(range(-1, 24), key=lambda j: r["scores"][field][j + 1])
    v = r["fields"][field]
    assert v["site"] == decision
    if decision:
        alphabet = emit.api.m.ALPHABET if key == "outside" else emit.api.ALPHABET
        decoded = "".join(
            alphabet[j - 1]
            for k, j in enumerate(r["paths"][decision - 1])
            if j and (k == 0 or r["paths"][decision - 1][k - 1] != j)
        )
    else:
        decoded = "?"
    assert v["value"] == (decoded or None)
    exact = int(bool(truth and decoded == truth and v["status"] != "incomplete"))
    located = int(matched(decision, r["boxes"], sites))
    if truth == "?" and not decision:
        assert exact
    return exact, located, int(any(matched(k, r["boxes"], sites) for k in range(1, 25)))


def check_row(row, out, truth, fold):
    data = {}
    vendor = fold == "vendors"
    for key, rec in out["arms"].items():
        if vendor:
            x, found, can = read(rec, 2, truth["available"], truth["value"], key)
            solo = int(truth["box"] is not None)
            assert (x * solo * found, solo * found, can) == tuple(
                row["arms"][key][n] for n in ("located", "selected", "possible")
            )
            stats = dict(
                exact=(x, 1),
                plain_exact=(x * truth["numeric"], int(truth["numeric"])),
                single_exact=(x * solo, solo),
                located=(x * solo * found, solo),
            )
        else:
            all_hits = []
            present = []
            placed = []
            for j, m in enumerate(truth["values"]):
                labels = (
                    [
                        truth["candidates"][i]["box"]
                        for i in m["ids"]
                        if truth["candidates"][i]["box"]
                    ]
                    if m["status"] == "present"
                    else []
                )
                hit, has, can = read(rec, j, labels, m["target"], key)
                note = row["arms"][key]["fields"][j]
                assert (hit, has, can) == tuple(
                    note[st] for st in ("exact", "location", "available")
                )
                all_hits.append(hit)
                present.append(m["status"] != "absent")
                placed.append(hit * has)
            p = sum(present)
            total = sum(all_hits)
            absent = sum(h for h, b in zip(all_hits, present) if not b)
            stats = dict(
                exact=(total, 5),
                present_exact=(total - absent, p),
                grounded=(sum(placed), p),
                absence_hit=(absent, 5 - p),
                all_five=(int(total == 5), 1),
                all_placed=(int(absent + sum(placed) == 5), 1),
                total=(all_hits[2], 1),
            )
        assert all(
            value[0] == row["arms"][key][field] for field, value in stats.items()
        )
        data[key] = stats
    return data


def recount(sub, rows):
    keys = sorted(set(k for k, _ in rows))
    units = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    samples = gen.integers(n, size=(10000, n))
    bounds = {}
    drift = 0.0
    checks = 0
    for k in ("outside", "empty", "first"):
        for metric, stored in sub["differences"][k].items():
            key = "exact" if metric == "vendor_mean" else metric
            val = np.zeros((3, n), dtype=np.float64)
            for g, r in rows:
                a, d = r["set"][key]
                b, e = r[k][key]
                assert d == e
                val[:, units[g]] += (a, b, d)
            a, b, d = val
            if metric == "vendor_mean":
                a = a / d
                b = b / d
                d = np.ones_like(b)
                for arr, u in [(a, "set"), (b, k)]:
                    assert isclose(sub["methods"][u][metric], float(arr.mean()))
            else:
                for arr, u in [(a, "set"), (b, k)]:
                    assert sub["methods"][u][metric] == arr.sum()
            if d.sum() == 0:
                assert stored is None
                continue
            den = d[samples].sum(1)
            test = den > 0
            z = (a - b)[samples].sum(1)[test] / den[test]
            quant = np.percentile(z, [2.5, 97.5])
            assert len(z) == stored["valid"]
            for x, y in zip(
                ((a - b).sum() / d.sum(), *quant),
                [stored["delta"], stored["low"], stored["high"]],
            ):
                drift = max(drift, abs(float(x - y)))
                assert abs(x - y) < 2e-13
            bounds[k, key if metric != "vendor_mean" else metric] = float(quant[0])
            checks += 1
    return dict(intervals=checks, maximum=drift, n=len(rows), groups=n), bounds


def main(pin):
    t, b = s.begin(
        "check", s.path("result"), s.R / "check.py", s.R / "grade.py", *l.bindings()
    )
    d = l.read("result", pin)
    data, lines = seal.closed(d["seal"])
    assert data["records"] == d["records"]
    parts = defaultdict(list)
    for pred, row, ref in zip(
        lines, c.consume(grade.OUTPUT, d["scores"]), grade.references(), strict=True
    ):
        fold, i, addr, company, truth = ref
        assert all(
            (r["index"], r["split"], r["source"]) == (i, fold, addr)
            for r in (pred, row)
        )
        assert row["vendor"] == company
        cases = check_row(row, pred, truth, fold)
        parts[fold].append((company if company is not None else i, cases))
    verified = {}
    lower = {}
    for k in emit.FOLDS:
        verified[k], lower[k] = recount(d["panels"][k], parts[k])
    g = lower["vendors"]
    plus = g["outside", "exact"] > 0
    score = sum(v["set"]["exact"][0] for _, v in parts["vendors"])
    ok = min(lower[k]["outside", "grounded"] for k in s.cord.FOLDS) > -0.03
    result = dict(
        new_totals=plus,
        printed_retention=ok,
        sum_sites=g["first", "exact"] > 0,
        leave_unknown=min(lower[k]["empty", "grounded"] for k in s.cord.FOLDS) > 0,
        replace=plus and ok,
        extra_total=plus and score > 73,
    )
    assert result == d["decision"] and sum(a["n"] for a in verified.values()) == 347
    print(verified, result)
    s.finish(
        "check",
        t,
        b,
        split=l.SPLIT,
        result=pin,
        panels=verified,
        decision=result,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
