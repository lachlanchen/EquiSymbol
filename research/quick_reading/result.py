"""Recover the matched paragraph blocks and compare the complete material returns."""

from collections import defaultdict
import math
import sys
import numpy as np
from . import study as s, measure as m
from .study import c


def difference(a, b):
    diff = [
        k
        for k in ("output", "details", "inserted", "length", "cuts", "error")
        if a.get(k) != b.get(k)
    ]
    x, y = a.get("probability"), b.get("probability")
    if x is None or y is None:
        delta = 0.0 if x == y else 1.0
    else:
        delta = abs(x - y)
        assert math.isfinite(delta)
    return diff, delta


class Check:
    def __init__(self):
        self.n = self.disagreements = self.different_probability = 0
        self.max_probability = 0.0
        self.first = None

    def add(self, a, b, label, archive=False):
        if archive:
            a = {k: a[k] for k in b}
        diff, delta = difference(a, b)
        self.n += 1
        self.max_probability = max(self.max_probability, delta)
        self.different_probability += int(delta != 0.0)
        if diff or delta > 1e-5:
            self.disagreements += 1
            if self.first is None:
                self.first = dict(at=label, changed=diff, delta=delta)


def ratio(x, y, indices):
    assert x.ndim == 1 and x.shape == y.shape and x.min() > 0 and y.min() > 0
    value = x.sum() / y.sum()
    result = dict(estimate=float(value))
    if indices is not None:
        draws = x[indices].sum(1) / y[indices].sum(1)
        result["interval"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return result


def estimate(rows, reps, blocks):
    draws = (
        np.random.Generator(np.random.PCG64(s.SEED)).integers(
            blocks, size=(10000, blocks)
        )
        if reps > 1
        else None
    )
    data = {}
    ratios = {}
    for name in s.METHODS:
        groups = [rows[j, b, name] for j in range(reps) for b in range(blocks)]
        times = [v["ns"] for r in groups for v in r["calls"]]
        cut = [v["extract"] for r in groups for v in r["calls"] if "extract" in v]
        loc = [sum(x["ns"] for x in r["calls"]) * 1e-9 for r in groups]
        for r, t in zip(groups, loc):
            assert 0 < t <= r["wall"] * 1e-9
        vecs = dict(seconds=loc)
        if reps > 1:
            vecs["joules"] = [r["board"]["joules"] for r in groups]
        axes = {k: np.asarray(x).reshape(reps, blocks).sum(0) for k, x in vecs.items()}
        if name == "eager":
            base = axes
        else:
            ratios[name] = {k: ratio(base[k], a, draws) for k, a in axes.items()}
        data[name] = dict(
            calls=len(times),
            median_and_p95_ms=(np.quantile(times, [0.5, 0.95]) * 1.0e-6).tolist(),
            extractions=len(cut),
            median_export_ms=float(np.median(cut) * 1e-6) if cut else None,
            **{k: float(x.sum() / reps) for k, x in axes.items()},
        )
    return dict(arms=data, ratio=ratios)


def verify(doc, orig, qs):
    gpu = doc["stage"] == "gpu"
    reps = 3 if gpu else 1
    plans = m.partition(qs, gpu)
    total = len(plans)
    assert doc["blocks"] == total == len(doc["turns"])
    seq = []
    for arm in s.METHODS:
        seq.append(("warm", -1, -1, arm, qs["warm"]))
    for rep in range(reps):
        for block, items in enumerate(plans):
            for arm in m.order(rep, block):
                for view in s.VIEWS:
                    seq.append((view, rep, block, arm, items[view]))
    matches = defaultdict(Check)
    led = defaultdict(dict)
    n = 0
    uid = set()
    cut = defaultdict(int)
    for row, (view, rep, j, arm, items) in zip(
        c.consume(s.W / doc["file"], doc["sha"]), seq, strict=True
    ):
        assert (row["view"], row["rep"], row["block"], row["arm"]) == (
            view,
            rep,
            j,
            arm,
        )
        led[view][rep, j, arm] = row
        if gpu:
            a, b = row["board"]["boundary"]
            x, y = a["boards"][0], b["boards"][0]
            assert x["uuid"] == y["uuid"] and x["id"] == y["id"] == 0
            uid.add(x["uuid"])
            assert math.isclose(
                (y["millijoules"] - x["millijoules"]) / 1000,
                row["board"]["joules"],
                abs_tol=1e-9,
            )
        else:
            assert row["board"] is None
        for v, ref in zip(row["calls"], items, strict=True):
            assert v["call"] == m.stamp(ref) and v["ns"] > 0
            where = (view, rep, j, v["call"])
            if arm == "eager":
                matches["archived"].add(v, orig[view, v["call"]], where, True)
            if "cuts" in v:
                cut[arm] += 1
                assert view == "intact" and v["extract"] > 0
            n += 1
    assert n == doc["examples"] and len(uid) == int(gpu)
    for view, table in led.items():
        for (rep, b, arm), row in table.items():
            if arm == "eager":
                continue
            for x, y in zip(row["calls"], table[rep, b, "eager"]["calls"], strict=True):
                assert x["call"] == y["call"]
                matches[arm].add(x, y, (view, rep, b, x["call"]))
    for j, check in enumerate(doc["turns"]):
        for arm in s.METHODS[1:]:
            for i in range(max(len(check[arm]), len(check["eager"]))):
                a, b = (check[k] for k in (arm, "eager"))
                matches[arm + "-turns"].add(
                    a[i] if i < len(a) else dict(error="absent"),
                    b[i] if i < len(b) else dict(error="absent"),
                    (j, i),
                )
    times = {k: estimate(led[k], reps, total) for k in s.VIEWS}
    return dict(
        calls=n,
        comparisons={k: vars(v) for k, v in matches.items()},
        times=times,
        complete_page_access=dict(cut),
        blocks=total,
        repeats=reps,
        board=sorted(uid),
        setup_seconds=doc["setup_ns"] * 1e-9,
    )


def main(gpu, cpu):
    t, b = s.begin("result", s.A / "gpu.json", s.A / "cpu.json")
    ref = s.old.read("lines", s.REFERENCE)
    images = {
        (r["part"], m.stamp(r["ref"])): m.project(r)
        for r in s.old.rows(ref, "lines.jsonl.gz")
    }
    assert len(images) == 964
    qs, _ = m.original.queries(ref["render"])
    data = {
        name: verify(s.read(name, pin), images, qs)
        for name, pin in [("gpu", gpu), ("cpu", cpu)]
    }
    stable = all(
        not x["disagreements"]
        for k, d in data.items()
        for arm, x in d["comparisons"].items()
        if k == "gpu" or arm != "archived"
    )
    speed = data["gpu"]["times"]["intact"]["ratio"]["indexed"]["seconds"]
    qualifies = stable and speed["interval"][0] > 1.1
    s.finish(
        "result", t, b, devices=data, stable=stable, speed=speed, qualified=qualifies
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
