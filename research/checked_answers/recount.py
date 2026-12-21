"""Retally the selections by deleting entire views and settings, without the selector."""

from itertools import product
from collections import Counter
import sys
import numpy as np

from research.visual_dialogue import common as c
from . import study as s


def independently(data, stored):
    credit, actual = data
    assert (stored["row"], stored["photo"]) == (credit["row"], credit["photo"])
    outputs = {
        cell: (r["visible"], r["text"])
        if r["stop"] in ("stop", "close") and (r["text"] or "").strip()
        else None
        for cell, r in actual.items()
    }
    views = ("photograph", "typed")
    models = ("ink", "original", "answer")
    panel = list(product(views, models))

    def chosen(slots, passes):
        result = []
        for cell in slots:
            candidate = outputs[cell]
            if candidate is not None and passes(
                [k for k in slots if outputs[k] == candidate]
            ):
                if not result or candidate != outputs[result[0]]:
                    result.append(cell)
        assert len(result) <= 1
        return result[0] if result else None

    def visible(cells):
        return all(
            any(i != view and j != setting for i, j in cells)
            for view, setting in product(views, {a for _, a in cells})
        )

    def check(group):
        def qualifies(cells):
            return visible(
                [(views[1 - views.index(v)] if m == group else v, m) for v, m in cells]
            )

        return qualifies

    calls = stored["calls"]
    expected = {}
    for suffix, slots in (
        ("crossed", panel),
        ("shuffle_crossed", list(product(views, ("shuffle", "original", "answer")))),
    ):
        expected[suffix] = chosen(slots, visible)
    for col in models:
        expected["flip_" + col] = chosen(panel, check(col))
    expected["pooled"] = chosen(panel, lambda t: len(t) >= 4)
    expected["unanimous"] = chosen(panel, lambda t: len(t) == 6)
    for v in views:
        expected[v] = chosen([k for k in panel if k[0] == v], lambda t: len(t) >= 2)
    for name, left, right in (
        ("both_ink", "ink", "ink"),
        ("ink_original", "ink", "original"),
        ("original_ink", "original", "ink"),
    ):
        expected[name] = chosen(
            [(views[0], left), (views[1], right)], lambda t: len(t) == 2
        )
    for k in outputs:
        expected["_".join(k)] = k if outputs[k] is not None else None
    observed = {}
    for key, cell in expected.items():
        if cell is None:
            assert stored["selected"][key] is None
            observed[key] = -1
        else:
            assert stored["selected"][key] == "-".join(cell)
            observed[key] = min(10, 3 * credit["scores"][cell[1]][cell[0]]["matched"])
    assert observed == stored["credit"]
    read = [tuple(z.split("-")) for z in calls]
    assert all(cell in panel for cell in read) and len(read) == len(set(read))
    assert chosen(read, visible) == expected["crossed"]
    assert sum(len(actual[cell]["feedback"]) for cell in read) == stored["actions"]
    assert sum(len(actual[cell]["feedback"]) for cell in panel) == stored["all_actions"]
    if expected["pooled"] is not None:
        supporting = outputs[expected["pooled"]]
        assert stored["split"] == [
            sum(outputs[v, m] == supporting for m in models) for v in views
        ]
    else:
        assert not stored["split"]
    return observed


def numerical(data, rows, report, draws=s.DRAWS):
    obs = [independently(d, r) for d, r in zip(data, rows, strict=True)]
    order = sorted(obs[0])
    labels = {k: j for j, k in enumerate(dict.fromkeys(r["photo"] for r in rows))}
    index = [labels[r["photo"]] for r in rows]
    value = np.asarray([[r[k] for k in order] for r in obs], dtype=np.int64)
    assert len(labels) == report["photos"] and len(rows) == report["questions"]
    for k, a in zip(order, value.T, strict=True):
        assert report["totals"][k] == dict(
            n=len(rows),
            issued=int(sum(a >= 0)),
            zero=int(sum(a == 0)),
            full=int(sum(a == 10)),
            tenths=int(sum(a[a > 0])),
        )
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    blocks = [np.ones((1, len(rows)), dtype=np.int32)]
    matrix = np.stack(
        [value >= 0, np.maximum(value, 0), value == 0, value == 10], axis=2
    ).astype(np.float64)
    packed = matrix.reshape(len(rows), -1)
    for i in range(0, draws, 53):
        batch = rng.integers(0, len(labels), size=(min(53, draws - i), len(labels)))
        w = np.zeros(batch.shape, dtype=np.int32)
        np.add.at(w, (np.arange(len(batch))[:, None], batch), 1)
        blocks.append(w[:, index])
    sims = []
    for q in blocks:
        totals = (q @ packed).reshape(len(q), len(order), 4)
        denom = q.sum(axis=1)[:, None]
        n, sc, z, f = np.moveaxis(totals, 2, 0)
        sims.append(
            np.stack(
                [
                    n / denom,
                    sc / (10 * denom),
                    sc / (10 * n),
                    z / n,
                    f / n,
                    (sc - 8 * n) / (2 * denom),
                    (sc - 5 * n) / (5 * denom),
                ],
                axis=1,
            )
        )
    maps = dict(zip(order, np.moveaxis(np.concatenate(sims), 2, 0), strict=True))
    maps["mean_flips"] = (
        sum(maps["flip_" + x] for x in ("answer", "original", "ink")) / 3
    )
    results = report["metrics"]
    worst = 0.0
    for condition, metrics in results.items():
        a = (
            maps[condition]
            if condition in maps
            else maps["crossed"] - maps[condition.split("-", 1)[1]]
        )
        low, high = np.quantile(a[1:], [0.025, 0.975], axis=0)
        for j, key in enumerate(
            (
                "coverage",
                "credit",
                "answered_credit",
                "answered_zero",
                "answered_full",
                "value",
                "equal_cost",
            )
        ):
            observed = metrics[key]
            err = max(
                abs(a[0, j] - observed["mean"]),
                abs(low[j] - observed["lower"]),
                abs(high[j] - observed["upper"]),
            )
            worst = max(worst, float(err))
    assert worst < 1e-12
    gates = report["gates"]
    admit = (
        results["crossed"]["coverage"]["mean"] >= 0.5
        and results["crossed"]["answered_zero"]["upper"] < 0.05
    )
    primary = admit and all(
        results["crossed-" + k]["value"]["lower"] > 0
        for k in (
            "pooled",
            "mean_flips",
            "photograph_ink",
            "typed_original",
            "photograph",
            "typed",
        )
    )
    assert primary == report["recommend"]
    assert report["grouping"] == (
        primary and results["crossed-shuffle_crossed"]["value"]["lower"] > 0
    )
    assert all(gates.values()) == report["grouping"]
    hist = Counter(len(row["calls"]) for row in rows)
    missed = [r["pooled"] for r in obs if r["crossed"] < 0 and r["pooled"] >= 0]
    diff = report["diagnostics"]["removed"]
    assert diff["n"] == len(missed) and diff["tenths"] == sum(missed)
    assert abs(diff["value_gain"] - results["crossed-pooled"]["value"]["mean"]) < 1e-12
    assert report["diagnostics"]["six_wrong"] == sum(o["unanimous"] == 0 for o in obs)
    return dict(
        questions=len(obs),
        histogram=hist,
        rules=len(order),
        resampled=len(results) * 7,
        worst=worst,
        recommend=primary,
    )


def main(pin):
    start = s.start("recount")
    report = c.read(s.A / "result.json", pin)
    refs = report["evidence"]
    data, bound = s.source(refs["seal"], refs["grade"], refs["recount"])
    rows = list(c.consume(s.W / "rows.jsonl.gz", report["ledger"]))
    c.verify(report["bindings"])
    checks = numerical(data, rows, report)
    bound.update(c.pins([s.R / "recount.py", s.A / "result.json"]))
    s.write("recount", start, bound, result=pin, **checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
