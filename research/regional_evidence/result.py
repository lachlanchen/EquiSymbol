"""Compute the six predeclared comparisons once all views have been sealed."""

import sys
from zipfile import ZipFile
import numpy as np
from research.answer_region import (
    study as old,
    seal as previous,
    result as origin,
    source,
    fetch,
)
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import regional_evidence as e, regional_learning as l
from . import study as s, seal, emit

SEED = 1200435
DRAWS = 10000
LEDGER = "region-costs.jsonl.gz"
GROUPS = ("all", "new", "repeated")
METRICS = ("iou", "product", "both", "area", "empty", "miss", "gap")


def acquire(pin):
    stamp = s.read("seal", pin)
    emitted = seal.read(stamp["emit"])
    if (
        not stamp["passed"]
        or stamp["verified"]["views"] != emitted["calls"]
        or stamp["ledger"] != emitted["ledger"]
    ):
        raise ValueError("Unverified prediction ledger")
    check = old.read("recount", s.PREVIOUS)
    if not check["passed"] or check["photos"] != s.VALID:
        raise ValueError("Original recount incomplete")
    scores = old.read("result", check["result"])
    if old.read("seal", scores["seal"])["emit"] != s.OUTPUT:
        raise ValueError("Unmatched evidence")
    metadata, training, rows = source.sources(emitted["source"])
    source.edition(metadata["edition"], ["masks"])
    ledger = c.consume(old.W / origin.LEDGER, scores["ledger"])
    new = c.consume(s.W / emit.LEDGER, emitted["ledger"])
    known = {row["print"] for row in training}
    with ZipFile(fetch.archive("masks")) as z:
        for i, (src, prior) in enumerate(zip(rows, ledger, strict=True)):
            views = {key: next(new) for key in s.FRAMES}
            for key, item in views.items():
                if (
                    item["ordinal"] != i
                    or item["view"] != key
                    or prior["ordinal"] != i
                    or item["size"] != src["size"]
                    or item["grid"] != src["grid"]
                    or item["image"] != prior["image"]
                    or src["rgb"] != prior["image"]
                ):
                    raise ValueError("Incorrect reference order")
            binary = source.mask(z.read(src["member"][:-4] + ".png"), src["size"])
            if int(binary.sum()) != prior["labels"]["pixels"]:
                raise ValueError("Area drift")
            yield (
                src,
                prior,
                views,
                binary,
                ("repeated" if src["print"] in known else "new"),
            )
    if next(new, None) is not None:
        raise ValueError("Extra views")


def diagnostic(a, b, q, z, regret):
    """Left side of the theorem and its upper bound in natural units."""
    w = a + q * b
    total = w.sum()

    def terms(pos, price):
        loc = pos > 0
        return pos[loc] @ (np.log(pos[loc] / w[loc]) + np.logaddexp(0.0, price[loc]))

    d = float((terms(a, -z) + terms(q * b, z)) / total)
    lhs = float((regret / total) ** 2)
    if d < -1e-11 or lhs > 4 * d + 1e-10:
        raise ArithmeticError("Regret bound failed")
    return dict(excess=d, scaled_squared=lhs, slack=4 * d - lhs)


def measure(a, b, q, cells, credit):
    true = int(a[cells].sum())
    other = int(b[cells].sum())
    union = int(a.sum()) + other
    iou = true / union
    regret = q * union - true
    gap = q - iou
    signed = a - q * b
    independent = (
        np.maximum(signed[~cells], 0).sum() + np.maximum(-signed[cells], 0).sum()
    )
    if gap < -1e-12 or abs(independent - regret) > 1e-6:
        raise ArithmeticError("Regret identity failed")
    return dict(
        area=(true + other) / int(a.sum() + b.sum()),
        intersection=true,
        union=union,
        iou=iou,
        product=iou * credit,
        both=iou >= 0.5 and credit >= 1 - 1.0e-10,
        empty=true + other == 0,
        miss=true == 0,
        gap=gap,
        regret=regret,
    )


def observations(pin):
    for src, prior, views, binary, kind in acquire(pin):
        hw = tuple(src["grid"])
        m = e.geometry(src["size"], hw)
        y, x = np.nonzero(binary)
        h, w = hw
        yy = (2 * y + 1) * h // (2 * binary.shape[0])
        xx = (2 * x + 1) * w // (2 * binary.shape[1])
        a = np.bincount(yy * w + xx, minlength=h * w).reshape(hw)
        b = m - a
        _, i, u, _ = l.best(a, b)
        q = i / u
        row = dict(
            ordinal=src["ordinal"],
            image=src["rgb"],
            kind=kind,
            limit=q,
            oracle=[i, u],
            views={},
        )
        for key, item in views.items():
            score = prior["credit"][key]["primary"]
            data = {}
            for mode in e.VARIANTS:
                cells = previous.unpack(item["masks"][mode], hw)
                v = measure(a, b, q, cells, score)
                if mode in ("after", "paired"):
                    ref = prior["localization"][key][mode]
                    if v["intersection"] != ref["intersect"] or any(
                        v[k] != ref[k]
                        for k in ("union", "iou", "area", "product", "both")
                    ):
                        raise ValueError("Previous answer or mask changed")
                if mode.endswith("_cost"):
                    z = (
                        np.frombuffer(bytes.fromhex(item["logits"][mode]), "<f4")
                        .astype(np.float64)
                        .reshape(hw)
                    )
                    v.update(diagnostic(a, b, q, z, v["regret"]))
                data[mode] = v
            row["views"][key] = dict(credit=score, models=data)
        yield row
        if (row["ordinal"] + 1) % 256 == 0:
            print("scored", row["ordinal"] + 1, flush=True)


def describe(rows):
    def view(k):
        out = {}
        for mode in e.VARIANTS:
            fields = METRICS + (
                ("excess", "scaled_squared", "slack") if mode.endswith("_cost") else ()
            )
            sample = [r["views"][k]["models"][mode] for r in rows]
            cols = {field: [x[field] for x in sample] for field in fields}
            out[mode] = {
                a: (sum(v) if a in ("both", "empty", "miss") else float(np.mean(v)))
                for a, v in cols.items()
            }
        return dict(
            credit=float(np.mean([r["views"][k]["credit"] for r in rows])), models=out
        )

    return dict(
        n=len(rows),
        unique=len({r["image"] for r in rows}),
        limit=float(np.mean([r["limit"] for r in rows])),
        views={key: view(key) for key in s.FRAMES},
    )


def contrasts(row):
    m = row["views"]
    out = {}
    for k in ("intact", "typed"):
        methods = m[k]["models"]
        for name, x in methods.items():
            out[k + "_" + name + "_minus_exchange"] = (
                x["iou"] - m["exchanged"]["models"][name]["iou"]
            )
            if name != e.PRIMARY:
                for metric in ("iou", "product", "both"):
                    out[k + "_" + metric + "_minus_" + name] = (
                        methods[e.PRIMARY][metric] - x[metric]
                    )
                if name != "after":
                    out[k + "_" + name + "_minus_after"] = (
                        x["iou"] - methods["after"]["iou"]
                    )
    return out


def series(rows):
    keys = list(contrasts(rows[0]))
    values = np.array([[d[k] for k in keys] for d in map(contrasts, rows)])
    index = {}
    ids = [index.setdefault(r["image"], len(index)) for r in rows]
    total = np.zeros((len(index), len(keys)))
    np.add.at(total, ids, values)
    return keys, total, np.bincount(ids), values


def bootstrap(rows, draws=DRAWS):
    keys, total, count, values = series(rows)
    n = len(count)
    rng = np.random.Generator(np.random.PCG64(SEED))
    result = []
    for j in range(0, draws, 128):
        take = min(draws - j, 128)
        samples = rng.integers(n, size=(take, n)) + n * np.arange(take)[:, None]
        mass = (
            np.bincount(samples.ravel(), minlength=n * take)
            .reshape(take, n)
            .astype(np.float64)
        )
        result.append((mass @ total) / (mass @ count)[:, None])
    lo, hi = np.quantile(np.concatenate(result), [0.025, 0.975], axis=0)
    return {
        k: dict(
            delta=float(values[:, j].mean()),
            low=float(lo[j]),
            high=float(hi[j]),
            gains=int((values[:, j] > 0).sum()),
            losses=int((values[:, j] < 0).sum()),
        )
        for j, k in enumerate(keys)
    }


def decide(intervals):
    allrows = intervals["all"]
    keys = [
        "intact_iou_minus_" + m for m in ("after", "relative_area", "relative_ratio")
    ]
    keys += ["intact_product_minus_after", "intact_relative_cost_minus_exchange"]
    needed = {key: allrows[key]["low"] > 0 for key in keys}
    needed["new_intact_iou_minus_after"] = (
        intervals["new"]["intact_iou_minus_after"]["low"] > 0
    )
    check = allrows["typed_iou_minus_after"]
    return dict(
        requirements=needed,
        passed=all(needed.values()),
        normalization=allrows["intact_iou_minus_pooled_cost"]["low"] > 0,
        typed_behind=check["delta"] < 0,
        typed_clear_loss=check["high"] < 0,
    )


def main(pin):
    start = s.start("result")
    bound = s.bind(
        "result",
        s.path("seal"),
        s.path("emit"),
        s.R / "seal.py",
        s.R / "emit.py",
        s.M / "regional_learning.py",
        old.path("result"),
        old.path("recount"),
        old.R / "result.py",
        old.R / "seal.py",
    )
    rows = list(observations(pin))
    groups = {k: [x for x in rows if x["kind"] == k or k == "all"] for k in GROUPS}
    if [len(g) for g in groups.values()] != [1131, 514, 617] or len(
        {v["image"] for v in rows}
    ) != 1128:
        raise ValueError("Cohort mismatch")
    agg = {k: describe(a) for k, a in groups.items()}
    conf = {k: bootstrap(a) for k, a in groups.items()}
    sha = c.rows(s.W / LEDGER, rows)
    s.release(
        "result",
        start,
        bound,
        seal=pin,
        previous=s.PREVIOUS,
        ledger=sha,
        groups=agg,
        intervals=conf,
        decision=decide(conf),
        seed=SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
