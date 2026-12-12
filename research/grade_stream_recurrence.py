"""Score the joint recurring-sign release in two strictly separated frequency strata."""

from __future__ import annotations

import sys
import time
from collections import Counter
import numpy as np

from radial.stream_factor_code import Factors
from research.stream_bronze import (
    PUBLIC,
    LOCAL,
    read,
    write,
    sha,
    safe,
    receipt,
    lines,
    projection,
    HAN,
)
from research.stream_recurring_trials import KEY, QUERY, check
from research.emit_stream_recurrence import fitted, RAW, PANEL, OUT, ARMS
from research.train_stream_recurrence import MODEL, signature
from research.stream_exam_kit import load_rows, save_rows

FINAL = PUBLIC / "result.json"
SEED = 20261230


def paired(group):
    if not group:
        return None
    values = np.array([[x["arms"][a]["one"] for a in ARMS] for x in group], dtype="i8")
    rng = np.random.default_rng(SEED)
    # Compute blockwise to keep peak memory bounded on CPU.
    samples = np.empty((10000, len(ARMS) - 1))
    for j in range(0, 10000, 250):
        ids = rng.integers(0, len(group), size=(250, len(group)))
        wins = values[ids].sum(1)
        samples[j : j + 250] = (wins[:, 0:1] - wins[:, 1:]) / len(group)
    deltas = {}
    for i, a in enumerate(ARMS[1:]):
        x = values[:, 0] - values[:, 1 + i]
        deltas[a] = dict(
            improved=int((x > 0).sum()),
            lost=int((x < 0).sum()),
            gain=float(x.mean()),
            interval=np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
        )
    return deltas


def table(group):
    return dict(
        types=len(group),
        known=sum(x["known"] for x in group),
        encounters=sum(x["lines"] for x in group),
        unique_windows=sum(x["unique"] for x in group),
        isolated_type_mean=float(np.mean([x["single"] / x["lines"] for x in group])) if group else None,
        isolated_correct=sum(x["single"] for x in group),
        arms={a: {m: sum(y["arms"][a][m] for y in group) for m in ["one", "five", "tie"]} for a in ARMS},
    )


def recheck(queries, keys):
    # Independent derivation of the answer ledger in positional order.
    avoid = set(lines("train") + lines("background"))
    gold = {}
    for i, s in enumerate(lines("test")):
        if s in avoid:
            continue
        avoid.add(s)
        for j, c in enumerate(projection(s)):
            if HAN.fullmatch(c):
                gold.setdefault(c, {}).setdefault(i, []).append(j)
    for i, ((c, t), k, q) in enumerate(zip(gold.items(), keys, queries, strict=True)):
        assert c == k["answer"] and i == k["id"] == q["id"]
        assert k["source"] == [dict(ordinal=idx, slots=v) for idx, v in t.items()]
        assert len(k["source"]) == len(q["cases"])


def main(pin):
    start = time.perf_counter()
    cg = safe()
    if FINAL.exists() or not pin or sha(OUT) != pin:
        raise ValueError("need external prediction digest")
    h = read(OUT)
    if (
        h["panel"] != PANEL
        or h["code"] != sha("research/emit_stream_recurrence.py")
        or h["inputs"] != signature()
        or h["cost"]["swap_bytes"]
    ):
        raise ValueError("changed model or method")
    src = check(PANEL)
    fit = fitted(h["fit"])
    assert h["count"] == h["matched_order_and_pixels"] == src["types"] and h["docs"] == src["questions"]
    cases = list(load_rows(RAW, h["files"][RAW.name]))
    queries = list(load_rows(QUERY, src["queries"]))
    assert len(cases) == len(queries) == h["count"]
    assert sha(MODEL / "counts.npz") == fit["files"]["counts.npz"]
    with np.load(MODEL / "counts.npz", allow_pickle=False) as m:
        chars = "".join(map(chr, m["chars"][: len(m["prior"])]))
        windows = m["windows"]
    channel = Factors(len(chars))
    for i, (c, q) in enumerate(zip(cases, queries, strict=True)):
        assert i == c["id"] == q["id"] and c["swapped"] != c["shape"] == q["shape"]
        assert len(c["documents"]) == len(c["isolated"]) == len(c["slots"]) == len(q["cases"])
        assert len(c["donors"]) + 1 == c["unique"]
        assert tuple(c["arms"]) == ARMS
        assert c["arms"]["first"]["text"] == c["isolated"][0]["text"]
        for v in (*c["arms"].values(), *c["isolated"]):
            r = channel.recover(bytes.fromhex(v["carrier"]))
            assert len(set(r.ids)) == len(r.ids) == 5 and "".join(chars[j] for j in r.ids) == v["text"]
            assert sum(int(a) + int(b) for a, b in r.errors) == 0
    keys = list(load_rows(KEY, src["private_targets"]))
    recheck(queries, keys)
    frequency = Counter(chars[i] for i in windows[:, -1])
    scored = []
    for case, k in zip(cases, keys, strict=True):
        target = k["answer"]
        assert [t["slot"] for t in case["slots"]] == [z["slots"][0] for z in k["source"]]

        def measure(v):
            return dict(
                one=int(v["text"][0] == target), five=int(target in v["text"]), tie=int(v["ties"] > 1)
            )

        scored.append(
            dict(
                id=k["id"],
                known=target in chars,
                seen=bool(frequency[target]),
                lines=len(k["source"]),
                unique=case["unique"],
                arms={a: measure(v) for a, v in case["arms"].items()},
                single=sum(v["text"][0] == target for v in case["isolated"]),
            )
        )
    repeated = [v for v in scored if v["lines"] > 1]
    assert len(repeated) == src["multi"]
    comparisons = paired(repeated)
    flags = dict(
        types=len(repeated) >= 20,
        preserved=h["matched_order_and_pixels"] == len(keys),
        first=comparisons["first"]["interval"][0] > 0,
        exchange=comparisons["exchange"]["interval"][0] > 0,
    )
    bands = {
        label: table([v for v in scored if lo <= v["lines"] <= hi])
        for label, lo, hi in (
            ("one", 1, 1),
            ("two", 2, 2),
            ("three_to_five", 3, 5),
            ("six_to_ten", 6, 10),
            ("more", 11, 10**7),
        )
    }
    ledger = save_rows(LOCAL / "grades.jsonl.gz", scored)
    write(
        FINAL,
        dict(
            freeze=pin,
            code=sha(__file__),
            grades=ledger,
            all_types=table(scored),
            repeated=table(repeated),
            strata=bands,
            known=table([v for v in repeated if v["known"]]),
            seen_task=table([v for v in repeated if v["seen"]]),
            distinct=table([v for v in repeated if v["unique"] > 1]),
            bootstrap=dict(pairs=comparisons, draws=10000, seed=SEED),
            decision=flags,
            passed=all(flags.values()),
            cost=receipt(cg, start),
        ),
    )
    print("graded", sha(FINAL), flags, [(a, k["one"]) for a, k in table(repeated)["arms"].items()])


if __name__ == "__main__":
    main(sys.argv[1])
