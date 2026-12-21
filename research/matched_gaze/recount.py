"""Independent score, resampling and interaction checks for the two linked studies."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import fsum, sqrt
from statistics import median
import sys

import numpy as np
import pyarrow.parquet as pq

from research.reading_field import study as d, validation, recount as check
from research.reading_field.study import c
from research.optimal_view import bench, audit as earlier
from . import series as s, judge, audit

N = 2801
M = 500
DRAWS = 10000
NEW = ("variable", "full1280", "full2560")
FIXED = ("field", "whole")
MODES = ("field", "variable")


def groups(photos):
    members = defaultdict(list)
    for i, page in enumerate(photos):
        members[page].append(i)
    return [members[k] for k in sorted(members)]


class Resampling:
    def __init__(self, group, seed, draws):
        self.group = group
        self.weight = check.draws(len(group), draws, seed)
        self.n = sum(map(len, group))
        self.sizes = np.array(list(map(len, group)))
        self.denominator = self.weight @ self.sizes
        self.errors = []

    def confirm(self, target, totals):
        samples = (self.weight @ np.array(totals)) / self.denominator
        self.errors.append(check.check_interval(target, samples))

    def evaluate(self, delta, bounds, rows):
        assert abs(delta - fsum(rows) / self.n) < 1e-11
        self.confirm(bounds, [fsum(rows[i] for i in g) for g in self.group])


def metrics(arm, data, key, scope="scores"):
    return [float(t[scope][arm][key]) for t in data]


def summary(expected, items):
    for k in ("empty", "exact", "stop", "literal", "invalid"):
        assert expected[k] == sum(int(x[k]) for x in items)
    assert abs(expected["anls"] - fsum(x["anls"] for x in items) / len(items)) < 1e-12


def changes(values):
    return sum(d > 0 for d in values), sum(d < 0 for d in values), values.count(0)


def resolution(ledger, ref, draws=DRAWS):
    group = groups(row["picture"] for row in ledger)
    assert ref["images"] == len(group) and ref["questions"] == len(ledger)
    assert ref["seed"] == 1200411 and ref["draws"] == draws
    sample = Resampling(group, 1200411, draws)
    for k in (*NEW, *FIXED):
        info = ref["arms"][k]
        summary(info, [v["scores"][k] for v in ledger])
        sample.evaluate(info["anls"], info["bounds"], metrics(k, ledger, "anls"))
        if k in NEW:
            seconds = [r["timed"][k] for r in ledger]
            assert abs(ref["arms"][k]["mean_s"] - fsum(seconds) / len(seconds)) < 1e-12
            assert abs(info["busy_s"] - fsum(seconds)) < 1e-8
            assert info["median_s"] == median(seconds)

    def contrast(left, right, info):
        for field in ("anls", "exact", "s"):
            if field == "s":
                if left not in NEW or right not in NEW:
                    assert field not in info
                    continue
                v = [r["timed"][left] - r["timed"][right] for r in ledger]
                ratio = ref["arms"][right]["busy_s"] / ref["arms"][left]["busy_s"]
                assert abs(ratio - info["speed_ratio"]) < 1e-11
                assert info["matched_quality_faster"] == (
                    info["s"]["bounds"][1] < 0 and info["anls"]["bounds"][0] > -0.01
                )
            else:
                v = [
                    a - b
                    for a, b in zip(
                        metrics(left, ledger, field),
                        metrics(right, ledger, field),
                        strict=True,
                    )
                ]
            record = info[field]
            assert (record["greater"], record["less"], record["equal"]) == changes(v)
            sample.evaluate(record["delta"], record["bounds"], v)
        assert info["improves"] == (info["anls"]["bounds"][0] > 0)

    contrasts = ref["variable_minus"]
    for b in ("whole", "field", "full1280", "full2560"):
        contrast("variable", b, contrasts[b])
    for a in NEW[1:]:
        contrast(a, "whole", ref["uniform_minus_whole"][a])
    contrast("full2560", "full1280", ref["uniform_minus_whole"]["large_minus_small"])
    assert ref["improves_fixed"] == contrasts["field"]["improves"]
    assert ref["offer"] == all(
        contrasts[x]["improves"] for x in ("field", "whole", "full1280")
    )
    dist = ref["coverage"]
    assert dist["changed"] == sum(v["moved"] for v in ledger)
    assert dist["different_replies"] == sum(v["changed_output"] for v in ledger)
    assert dist["full_page"] == sum(v["area"] == v["sites"] for v in ledger)
    assert dist["histogram"] == Counter(f'{v["area"]}/{v["sites"]}' for v in ledger)
    z = sorted(v["area"] / v["sites"] for v in ledger)
    for p, t in zip(dist["quantiles"], dist["fractions"], strict=True):
        x = p * (len(z) - 1)
        a = int(x)
        assert abs(z[a] + (x - a) * (z[min(a + 1, len(z) - 1)] - z[a]) - t) < 1e-12
    return sample.errors


def interaction(values, mode, key):
    """Evaluate the squared norm on the full question by address array."""
    rows = [u["arms"][mode] for u in values]
    m = Counter(tuple(x["box"]) for x in rows)
    index = {k: j for j, k in enumerate(m)}
    labels = list(m.values())
    flow = [[0] * len(labels) for _ in rows]
    for line, row in zip(flow, rows, strict=True):
        line[index[tuple(row["box"])]] += 1
        line[index[tuple(row["given"])]] -= 1
    assert all(sum(col) == 0 for col in zip(*flow, strict=True))
    cost = sum(
        Fraction(q * q, t) for line in flow for q, t in zip(line, labels, strict=True)
    )
    total = fsum(float(row["own"][key]) - row["swap"][key] for row in rows)
    if not cost:
        assert total == 0
        return 0
    return total**2 / float(len(rows) * cost)


def assignment(ledger, ref, draws=DRAWS):
    group = groups(r["picture"] for r in ledger)
    assert ref["images"] == len(group) and ref["questions"] == len(ledger)
    assert ref["per_image"] == Counter(str(len(g)) for g in group)
    assert ref["seed"] == 1200415 and ref["draws"] == draws
    sample = Resampling(group, 1200415, draws)
    for m in MODES:
        info = ref["modes"][m]
        values = [r["arms"][m] for r in ledger]
        for name in ("own", "swap"):
            summary(info[name], [v[name] for v in values])
        assert info["changed_region"] == sum(x["box"] != x["given"] for x in values)
        assert info["changed_packet"] == sum(x["changed"] for x in values)
        assert info["supports_match"] == (info["anls"]["bounds"][0] > 0)
        for key in ("exact", "anls"):
            stated = info[key]
            changes_raw = [float(x["own"][key]) - x["swap"][key] for x in values]
            assert (stated["wins"], stated["losses"], stated["tied"]) == changes(
                changes_raw
            )
            sample.evaluate(stated["delta"], stated["bounds"], changes_raw)
            scaled = [None] * len(ledger)
            total_mse = []
            n = 0
            support = 0
            for g in group:
                for i in g:
                    scaled[i] = changes_raw[i] - changes_raw[i] / len(g)
                total_mse.append(interaction([ledger[i] for i in g], m, key))
                n += int(abs(fsum(changes_raw[i] for i in g)) > 1e-11)
                support += any(values[i]["box"] != values[i]["given"] for i in g)
            sample.evaluate(stated["scaled"], stated["scaled_bounds"], scaled)
            assert (
                stated["nonzero_page_gap"] == n and stated["pages_changed"] == support
            )
            assert (
                abs(sqrt(fsum(total_mse) / len(ledger)) - stated["rms_lower"]) < 1e-12
            )
    return sample.errors


def references():
    for f in validation.shards():
        with pq.ParquetFile(f) as data:
            for block in data.iter_batches(
                batch_size=77, columns=["answers", "questionId"], use_threads=False
            ):
                answers = block.column(0).to_pylist()
                ids = block.column(1).to_pylist()
                yield from zip(ids, answers, strict=True)


def run(pin):
    t = s.begin("recount")
    signed = s.read("result", pin)
    pins = s.bind() | c.pins(
        [s.HERE / (k + ".py") for k in ("judge", "recount", "audit")]
        + [s.path("result")]
    )
    density = bench.check("result", signed["density"])
    verified = s.read("verified", signed["verified"])
    written = s.read("emit", verified["emit"])
    assert density["verified"] == written["verified"]
    prior = bench.check("verified", written["verified"])
    receipt, inputs, src, full = earlier.closed(prior["emit"], prior["small"])
    assert tuple(receipt["modes"]) == NEW
    assert len(inputs) == N and len(set(u["rgb"] for u in inputs)) == M
    perm = audit.independent(inputs)
    assert written["order"] == c.digest(c.orjson.dumps(perm)) == verified["order"]
    c.check(s.PRIVATE / s.FILES[1], written["files"][s.FILES[1]])
    exchanges = list(c.consume(s.PRIVATE / s.FILES[0], written["files"][s.FILES[0]]))
    surface = list(c.consume(d.HOME / "area-scores.jsonl.gz", density["grades"]))
    assigned = list(c.consume(judge.LEDGER, signed["grades"]))
    for i, (original, new, borrowed, r, u, x, donor, (name, refs)) in enumerate(
        zip(
            src["8b"],
            full,
            exchanges,
            surface,
            assigned,
            inputs,
            perm,
            references(),
            strict=True,
        )
    ):
        assert r["id"] == u["id"] == x["id"] == str(name) == borrowed["id"]
        assert i == r["i"] == u["index"] == borrowed["index"]
        assert (
            r["picture"]
            == x["rgb"]
            == u["picture"]
            == borrowed["rgb"]
            == inputs[donor]["rgb"]
        )
        assert c.digest(c.orjson.dumps(refs)) == u["reference"]
        assert u["donor"] == donor == borrowed["donor"]
        old = original["arms"]
        current = new["arms"]
        for mode in (*FIXED, *NEW):
            arm = (current if mode in NEW else old)[mode]
            out = arm["output"]
            assert r["scores"][mode] == check.compare(out["record"], refs)
            if mode in NEW:
                assert r["timed"][mode] == arm["busy_s"]
            if mode in MODES:
                row = u["arms"][mode]
                b = borrowed["arms"][mode]
                before = arm["region"]["box"]
                after = (src["8b"] if mode == "field" else full)[donor]["arms"][mode][
                    "region"
                ]["box"]
                assert row["box"] == before and row["given"] == b["box"] == after
                assert row["own"] == r["scores"][mode] and row["swap"] == check.compare(
                    b["output"]["record"], refs
                )
                assert row["changed"] == (b["output"]["packet"] != out["packet"])
        reg = current["variable"]["region"]
        assert r["sites"] == reg["sites"] and r["area"] == reg["area"]
        assert r["moved"] == (reg["box"] != old["field"]["region"]["box"])
        assert r["changed_output"] == (
            old["field"]["output"]["packet"] != current["variable"]["output"]["packet"]
        )
    err = resolution(surface, density) + assignment(assigned, signed)
    s.publish(
        "recount",
        t,
        pins,
        dict(
            result=pin,
            density=signed["density"],
            questions=N,
            images=M,
            raw_scores=N * 7,
            intervals=len(err),
            largest_interval_error=max(err),
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
