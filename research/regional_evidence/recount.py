"""Second projection, independent area arithmetic and paired interval replay."""

import sys
import numpy as np
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import regional_evidence as e
from . import study as s, result


def table(mask, hw):
    h, w = hw

    def position(size, slots):
        return np.searchsorted(
            (2 * size) * np.arange(1, slots),
            (1 + 2 * np.arange(size)) * slots,
            side="right",
        )

    y = position(len(mask), h)
    x = position(len(mask[0]), w)
    z = y[:, None] * w + x
    a = np.bincount(z[mask], minlength=h * w)
    b = np.bincount(z[~mask], minlength=h * w)
    return a, b


def optimum(a, b):
    # Sort patches by foreground fraction. Strict gaps are much larger
    # than binary64 spacing at the observed photo sizes. Verify in integers.
    ranked = np.argsort(-(a / (a + b)))
    hits = np.cumsum(a[ranked])
    denom = np.cumsum(b[ranked]) + a.sum()
    loc = np.argmax(hits / denom)
    h, d = int(hits[loc]), int(denom[loc])
    delta = d * a - h * b
    if int(delta[delta > 0].sum()) != h * int(a.sum()):
        raise ValueError("Prefix is not optimal")
    return h, d, delta


def check(a, b, info, credit, selected, h, d, delta):
    n = len(a)
    take = np.array(
        [
            byte & (128 >> j) != 0
            for byte in bytes.fromhex(selected["mask"])
            for j in range(8)
        ]
    )[:n]
    use = take.astype(int)
    hit, total, inc = map(int, (a @ use, (a + b) @ use, a.sum() + b @ use))
    actual = (
        hit,
        inc,
        hit / inc,
        hit / inc * credit,
        total / int((a + b).sum()),
        total == 0,
        hit == 0,
        2 * hit >= inc and credit >= 1 - 1e-10,
    )
    measured = tuple(
        info[k]
        for k in (
            "intersection",
            "union",
            "iou",
            "product",
            "area",
            "empty",
            "miss",
            "both",
        )
    )
    if actual != measured or int(use.sum()) != selected["selected"]:
        raise ArithmeticError("Different grade")
    missed = int(np.maximum(delta, 0).sum() - delta @ use)
    if missed != h * inc - d * hit:
        raise ArithmeticError("Regret not equal to weighted mistakes")
    if abs(info["gap"] - missed / (d * inc)) > 1e-12:
        raise ArithmeticError("Unscaled regret")
    err = abs(missed / d - info["regret"])
    if err > 1e-6:
        raise ArithmeticError("Scaled regret")
    return err


def resample(rows, summary, ref, draws):
    # Keep item-level contrasts in explicit blocks, recombine sampled clusters
    # by summing their scores in random-draw order.
    keys = list(ref)
    ids = {}
    for item in rows:
        ids.setdefault(item["image"], []).append(item)
    if summary["n"] != len(rows) or summary["unique"] != len(ids):
        raise ValueError("Incomplete group")
    raw = []
    for item in rows:
        v = item["views"]
        p = e.PRIMARY
        d = {}
        for source in ("intact", "typed"):
            here = v[source]["models"]
            for m in e.VARIANTS:
                d[f"{source}_{m}_minus_exchange"] = (
                    here[m]["iou"] - v["exchanged"]["models"][m]["iou"]
                )
                if m != p:
                    for score in ("product", "both", "iou"):
                        d[f"{source}_{score}_minus_{m}"] = (
                            here[p][score] - here[m][score]
                        )
                    if m != "after":
                        d[f"{source}_{m}_minus_after"] = (
                            here[m]["iou"] - here["after"]["iou"]
                        )
        if d.keys() != ref.keys():
            raise ValueError("Contrast list changed")
        raw.append([d[k] for k in keys])
    samples = np.array(raw, dtype=float)
    rank = {key: i for i, key in enumerate(ids)}
    totals = np.zeros((len(ids), len(keys)))
    for r, z in zip(rows, samples, strict=True):
        totals[rank[r["image"]]] += z
    count = np.array(list(map(len, ids.values())))
    rng = np.random.default_rng(1200435)
    points = []
    for j in range(0, draws, 37):
        pick = rng.integers(len(ids), size=(min(37, draws - j), len(ids)))
        points.append(totals[pick].sum(1) / count[pick].sum(1)[:, None])
    lo, hi = np.percentile(np.vstack(points), [2.5, 97.5], axis=0)
    err = 0.0
    for i, k in enumerate(keys):
        if (
            ref[k]["gains"] != (samples[:, i] > 0).sum()
            or ref[k]["losses"] != (samples[:, i] < 0).sum()
        ):
            raise ArithmeticError("Changed transition")
        err = max(
            err,
            abs(lo[i] - ref[k]["low"]),
            abs(hi[i] - ref[k]["high"]),
            abs(samples[:, i].mean() - ref[k]["delta"]),
        )
    for frame in s.FRAMES:
        agg = summary["views"][frame]
        for mode, metrics in agg["models"].items():
            for field, target in metrics.items():
                values = [v["views"][frame]["models"][mode][field] for v in rows]
                actual = (
                    sum(values)
                    if field in ("both", "miss", "empty")
                    else sum(values) / len(rows)
                )
                err = max(err, abs(target - actual))
    if err > 1e-10:
        raise ArithmeticError("Aggregate drift")
    return float(err)


def main(pin):
    begin = s.start("recount")
    obj = s.read("result", pin)
    bound = s.bind(
        "recount", s.path("result"), s.R / "result.py", s.R / "seal.py", s.R / "emit.py"
    )
    records = list(c.consume(s.W / result.LEDGER, obj["ledger"]))
    peak, checks = 0.0, 0
    for row, (src, prior, items, binary, kind) in zip(
        records, result.acquire(obj["seal"]), strict=True
    ):
        if (
            row["image"] != src["rgb"]
            or row["ordinal"] != src["ordinal"]
            or row["kind"] != kind
        ):
            raise ValueError("Roster disagreement")
        a, b = table(binary, src["grid"])
        h, d, delta = optimum(a, b)
        if h / d != row["limit"]:
            raise ValueError("Incorrect oracle ratio")
        for phase, item in items.items():
            data = row["views"][phase]
            if data["credit"] != prior["credit"][phase]["primary"]:
                raise ValueError("Different credit")
            for model in e.VARIANTS:
                peak = max(
                    peak,
                    check(
                        a,
                        b,
                        data["models"][model],
                        data["credit"],
                        item["masks"][model],
                        h,
                        d,
                        delta,
                    ),
                )
                checks += 1
    if (
        len(records) != s.VALID
        or checks != s.VALID * len(e.VARIANTS) * 3
        or obj["draws"] != 10000
    ):
        raise ValueError("Incomplete audit")
    worst = max(
        resample(
            [row for row in records if group == "all" or row["kind"] == group],
            obj["groups"][group],
            obj["intervals"][group],
            obj["draws"],
        )
        for group in result.GROUPS
    )
    if obj["decision"] != result.decide(obj["intervals"]):
        raise ValueError("Decision disagreement")
    s.release(
        "recount",
        begin,
        bound,
        result=pin,
        passed=True,
        photos=len(records),
        masks=checks,
        peak_regret_error=peak,
        peak_aggregate_error=worst,
        contrasts=sum(map(len, obj["intervals"].values())),
        decision=obj["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
