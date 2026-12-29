"""Certify the published winner independently by width, then first mark.

No trie or approximate answer filtering. Test every width capable of tying
the reported result, then every first glyph capable of tying at that width.
A wrong claimed mass greater than the true maximum cannot pass: a witnessed
exact sum must also reproduce the claim.
"""

from collections import defaultdict
from base64 import b64decode
from fractions import Fraction
from statistics import NormalDist
import sys

import numpy as np

from equisymbol.reading_on.agreement import joint
from . import study as s, emit
from .study import c, n


def verify(weights, words, winner):
    ends = np.cumsum(list(map(len, words)))
    remaining = np.repeat(ends, list(map(len, words))) - np.arange(len(weights))
    text = "".join(words)
    assert len(text) == len(weights)
    first = np.fromiter(map(ord, text), dtype=np.int64)
    # Use a different outward lattice and add all probability in a column
    # before testing its first marks. No per-row remaining-maximum bound.
    minimum = int(winner["numerator"]) >> (1074 - 40)
    ceiling = np.floor(np.ldexp(weights, 40)).astype(np.int64) + 1
    candidates = {}
    for j in np.flatnonzero(ceiling.sum(axis=0) > minimum).tolist():
        width = j + 1
        upper = np.bincount(first, weights=ceiling[:, j])
        chosen = (remaining >= width) & (upper[first] > minimum)
        bundles = defaultdict(list)
        for at in np.flatnonzero(chosen).tolist():
            bundles[text[at : at + width]].append(at)
        for seq, ids in bundles.items():
            num = 0
            for t in ids:
                source, den = float(weights[t, j]).as_integer_ratio()
                num += (source * (1 << 1074)) // den
            best = max(ids, key=lambda a: weights[a, j])
            candidates[seq] = (num, (ids[0], width), (best, width), len(ids))

    assert candidates
    lead = max(v[0] for v in candidates.values())
    tied = [v for v in candidates.values() if v[0] == lead]
    _, first, where, count = min(tied, key=lambda x: x[1])
    assert len(tied) == winner["ties"] and count == winner["occurrences"]
    assert (
        lead == int(winner["numerator"])
        and float(Fraction(lead, 1 << 1074)) == winner["prob"]
    )
    assert winner["proof"]["upper52"] <= winner["proof"]["lower52"] == lead >> 1022

    def address(x):
        k = next(i for i, end in enumerate(ends) if end > x[0])
        begin = x[0] - sum(map(len, words[:k]))
        return [k, begin, begin + x[1]]

    assert address(where) == [winner[k] for k in ("window", "start", "end")]
    assert address(first) == winner["first"]
    assert weights[where[0], where[1] - 1] == winner["witness_prob"]


def recompute(lock, db, replies):
    manifest, _, _ = s.inputs(lock["navigation"])
    checked = 0
    for mode in s.data.CASES:
        matrix, bias = emit.ledger(manifest, mode)
        offset = 0
        for row, issued in zip(db.rows, replies, strict=True):
            item = issued["arms"][mode]
            words = row["windows"]
            raw = matrix[offset : offset + len(words)]
            law = emit.law(raw, bias, list(map(len, words)))
            probs = joint(law)
            verify(probs, words, item)
            k, start, stop = item["route"]
            assert (
                item["route_prob"]
                == float(probs.max())
                == probs[sum(map(len, words[:k])) + start, stop - start - 1]
            )
            assert item["changed"] == (s.stream(words, item) != words[k][start:stop])
            assert (item["direct_s"] is not None) == (
                row["i"] < 16 or mode == "predict" and item["changed"]
            )
            checked += 1
            offset += len(words)
        assert offset == len(matrix)
        print(mode, checked, flush=True)
    assert checked == lock["outputs"]


def calibration(entries, mode):
    # Inverting the Wilson test at 1/2 requires a normalized excess > z.
    z = NormalDist().inv_cdf(0.975)
    group = sorted(
        [
            (r["values"][mode]["mass"], r["values"][mode]["exact"])
            for r in entries
            if r["panel"] != "further"
        ],
        reverse=True,
    )
    k = 0
    best = None
    for i, (p, outcome) in enumerate(group, 1):
        k += outcome
        if i < len(group) and group[i][0] == p:
            continue
        if i >= 32 and p > 0 and (2 * k - i) / i**0.5 > z:
            best = p, i, k
    return best


def check(group, items):
    n = len(items)
    assert group["n"] == n and group["changed"] == sum(x["changed"] for x in items)
    for k, rec in group["results"].items():
        for name in ("exact", "any"):
            assert rec[name] == sum(x["values"][k][name] for x in items)
        if k in group["accepted"]:
            vals = [x["values"][k] for x in items]
            accepted = [v for v in vals if v["accept"]]
            assert group["accepted"][k]["n"] == len(accepted)
            assert group["accepted"][k]["utility"] == 2 * sum(
                v["exact"] for v in accepted
            ) - len(accepted)
            order = sorted(range(n), key=lambda i: (-vals[i]["mass"], i))
            for pct, data in group["coverage"][k].items():
                ids = order[: int(np.ceil(int(pct) * n / 100))]
                assert len(ids) == data["n"]
                assert all(
                    data[metric] == sum(vals[i][metric] for i in ids)
                    for metric in ("exact", "any")
                )
    if "paired" not in group:
        return 0
    scores = {}
    for key in group["paired"]:
        systems, field = key.split("/")
        a, b = systems.split("-")
        scores[key] = np.asarray(
            [
                r["values"][a][field]
                - (
                    0
                    if b == "none"
                    else 2 * r["values"][a]["exact"] - 1
                    if b == "all"
                    else r["values"][b][field]
                )
                for r in items
            ],
            dtype=np.int16,
        )
    gen = np.random.default_rng(s.SEED)
    draw = gen.integers(n, size=(10000, n))
    for k, v in scores.items():
        data = group["paired"][k]
        actual = np.quantile(v[draw].mean(1), [0.025, 0.975])
        np.testing.assert_allclose(actual, data["interval"], atol=1e-14, rtol=0)
        assert data["gains"] == sum(v > 0) and data["losses"] == sum(v < 0)
        assert abs(v.mean() - data["difference"]) < 1e-14
    return len(scores)


def main(pin):
    t, b = s.begin(
        "recount",
        s.R / "audit.py",
        s.R / "emit.py",
        s.path("seal"),
        s.path("calibration"),
        s.path("result"),
        n.path("recount"),
    )
    result = s.read("result", pin)
    cal = s.read("calibration", result["calibration"])
    nav = n.read("recount", result["navigation_check"])
    lock, db, _, replies = s.verified(cal["seal"])
    recompute(lock, db, replies)
    items = list(c.consume(s.W / "scored.gz", result["files"]["scored.gz"]))
    original = n.read("result", nav["result"])
    prior = n.records(original, "metrics.gz")
    for row, tape, guess, ref, old in zip(
        items, db.rows, replies, n.records(db.meta, "answers.gz"), prior, strict=True
    ):
        assert all(row[k] == tape[k] for k in ("panel", "i", "collection", "clean"))
        assert ref["id"] == guess["id"]
        allowed = [c.digest(b64decode(v, validate=True)) for v in ref["alternatives"]]
        first = c.digest(b64decode(ref["canonical"], validate=True))
        for mode, r in row["values"].items():
            if mode == "transfer":
                assert all(old["values"][mode][k] == r[k] for k in ("exact", "any"))
                continue
            value = guess["arms"]["predict" if mode in ("address", "pooled") else mode]
            if mode == "address":
                i, j, end = value["route"]
                assert c.digest(db.ink(tape["windows"][i][j:end])) == r["display"]
                assert value["route_prob"] == r["mass"]
            else:
                assert value["display"] == r["display"] and value["prob"] == r["mass"]
            assert r["exact"] == (r["display"] == first) and r["any"] == (
                r["display"] in allowed
            )
            if "accept" in r:
                rule = cal["thresholds"][mode]
                assert r["accept"] == (rule is not None and r["mass"] >= rule["mass"])
                assert r["utility"] == (2 * r["exact"] - 1) * r["accept"]
    for k, rule in result["thresholds"].items():
        assert calibration(items, k) == (
            None if rule is None else (rule["mass"], rule["accept"], rule["exact"])
        )
    count = 0
    for name, panel in result["panels"].items():
        rows = [r for r in items if r["panel"] == name]
        count += check(panel, rows)
        core = [r for r in rows if r["clean"]]
        if core:
            count += check(panel["restricted"], core)
        else:
            assert panel["restricted"] is None
        for source, part in panel["by_source"].items():
            check(part, [r for r in rows if r["collection"] == source])
    held = result["panels"]["further"]
    good = {k for k, v in held["paired"].items() if v["interval"][0] > 0}
    allowed = {
        "address": nav["decision"]["eligible"],
        "pooled": {
            "pooled-address/exact",
            "pooled-other/exact",
            "pooled-transfer/exact",
        }
        <= good,
    }
    filters = {
        k: v
        and held["accepted"][k]["n"] >= 32
        and {k + "-none/utility", k + "-all/utility"} <= good
        for k, v in allowed.items()
    }
    assert result["decision"] == dict(quotation=allowed, filter=filters)
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        questions=len(items),
        outputs=lock["outputs"],
        intervals=count,
        verified=True,
        decision=result["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
