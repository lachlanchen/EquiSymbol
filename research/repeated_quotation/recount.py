"""Recompute elapsed time and agreement from primitive observations and prior outputs."""

from collections import Counter
import sys
from time import perf_counter
import numpy as np

from . import replay as r


OUT = r.OUT / "recount.json"


def audit(rows, summary):
    assert len(rows) == 32 and summary["requests"] == 64
    assert summary["seed"] == 20270130 and summary["draws"] == 10000
    widths = Counter(row["order"][0] for row in rows)
    assert sorted(widths.values()) == [10, 11, 11]
    grouped = {}
    match = {}
    for k in ("rescaled", "cached", "reduced"):
        counts = Counter(
            {
                "count": 0,
                "matches_reference": 0,
                "matches_lift": 0,
                "metadata": 0,
                "files": 0,
            }
        )
        for j, row in enumerate(rows):
            assert row["order"] == [
                ("rescaled", "cached", "reduced")[(i + j) % 3] for i in range(3)
            ]
            z = row["runs"][k]
            spent = z["open_ns"]
            assert (k == "rescaled") == (spent == z["optical_bytes"] == 0)
            x, y = z["queries_ns"]
            first = spent + x["export"]
            total = first + y["export"]
            before = spent + x["selection"] + y["selection"]
            ns = dict(pair=total, first=first, later=y["export"], both_selected=before)
            assert ns == z["ns"] and 0 < before < total
            group = (row["collection"], row["article"], k)
            grouped.setdefault(group, Counter()).update(ns)
            for i in range(2):
                ref = row["baseline"][i]
                h = z["prints"][i]
                assert (h == row["runs"]["reduced"]["prints"][i]) == z["same_output"][i]
                if z["same_output"][i]:
                    assert z["same_files"][i]
                counts["matches_reference"] += h == ref["reference"]
                counts["matches_lift"] += h == ref["lift"]
                counts["count"] += 1
                counts["metadata"] += z["same_output"][i]
                counts["files"] += z["same_files"][i]
        match[k] = dict(counts)
    assert summary["agreement"] == match
    gen = np.random.Generator(np.random.PCG64(20270130))
    weights = []
    order = []
    for section in r.prior.STRATA:
        ids = sorted({z["article"] for z in rows if z["collection"] == section})
        assert len(ids) == 4
        order.extend((section, i) for i in ids)
        visits = gen.integers(0, 4, (10000, 4))
        weights.append(np.column_stack([(visits == j).sum(1) for j in range(4)]))
    coefficients = np.column_stack(weights)
    good = True
    for t in ("first", "later", "pair", "both_selected"):
        v = {k: np.array([grouped[s, i, k][t] for s, i in order]) for k in match}
        for k, a in v.items():
            assert a.sum() / 1e9 == summary["seconds"][k][t]
        for other in ["rescaled", "cached"]:
            ref = summary["comparisons"][other][t]
            a, b = v[other], v["reduced"]
            assert (
                a.sum() / b.sum() == ref["ratio"]
                and (a.sum() - b.sum()) / 1e9 == ref["difference_s"]
            )
            for name, g in (
                ("interval", (coefficients @ a) / (coefficients @ b)),
                ("difference_limits", (coefficients @ (a - b)) / 1e9),
            ):
                bounds = np.percentile(g, [2.5, 97.5])
                assert np.allclose(bounds, ref[name], atol=1e-12, rtol=0)
                if name == "difference_limits" and t == "pair":
                    good = good and bool(bounds[0] > 0)
    equal = (
        match["reduced"]["matches_reference"]
        == match["cached"]["metadata"]
        == match["cached"]["files"]
        == 64
    )
    assert (
        equal == summary["exact"]
        and good == summary["faster"]
        and (equal and good) == summary["passed"]
    )
    return dict(
        calls=192, per_route=64, intervals=16, agreement=match, passed=equal and good
    )


def main(pin):
    start = perf_counter()
    root = r.cpu()
    if not __debug__ or OUT.exists() or r.sha(r.RECORD) != pin:
        raise ValueError("Release pin")
    data = r.read(r.RECORD)
    b = data["bindings"]
    assert r.materials(b["protocol"], b["proof"], b["control"], b["recount"]) == b
    rows = list(r.load_rows(r.LEDGER, data["ledger"]))
    for row, ((collection, idx, view), ref, page, questions) in zip(
        rows, r.grouped(b["prior_ledger"]), strict=True
    ):
        assert (row["collection"], row["article"], row["view"]) == (
            collection,
            idx,
            view,
        )
        assert row["page"] == r.sha256(page).hexdigest()
        assert row["questions"] == [r.sha256(t.encode()).hexdigest() for t in questions]
        assert row["baseline"] == [x["fingerprints"] for x in ref]
    checks = audit(rows, data)
    r.write(
        OUT,
        dict(
            result=pin, ledger=data["ledger"], resource=r.receipt(root, start), **checks
        ),
    )
    print("recount", r.sha(OUT), checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
