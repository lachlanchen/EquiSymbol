"""Post hoc conjunction bounds on an authenticated 640-question release."""

from collections import defaultdict
from itertools import groupby
import sys
import numpy as np
from research.visual_dialogue import common as c
from . import study as s

SEED = 1200783


def measure(runs):
    blocks = defaultdict(list)
    for k, both in groupby(runs, key=lambda r: r["pair"]):
        a, b = both
        assert a["slot"] == 0 and b["slot"] == 1 and a["library"] == b["library"]
        g = a["correct"] and b["correct"]
        r = max(x["rank"]["packed"]["rank"] for x in (a, b))
        j = a["joint"] and b["joint"]
        d = all(x["rank"]["direct"]["rank"] == 1 for x in (a, b))
        assert bool(j) == (r == 1 and g)
        blocks[a["library"]].append([int(z) for z in (k, r, g, j, d)])
    assert [len(blocks[k]) for k in s.FAMILIES] == [128, 128, 64]
    assert sorted(r[0] for v in blocks.values() for r in v) == list(range(320))
    rng = np.random.default_rng(SEED)
    sample = []
    result = {}
    for k in (*s.FAMILIES, "pooled"):
        records = (
            blocks[k] if k != "pooled" else [r for v in blocks.values() for r in v]
        )
        n = len(records)
        _, rank, given, success, direct = np.asarray(records).T
        if k != "pooled":
            sample.append((success - direct)[rng.integers(n, size=(10000, n))].sum(1))
            replicates = sample[-1]
        else:
            replicates = sum(sample)
        result[k] = dict(
            pages=n,
            direct_ceiling=int(direct.sum()),
            packed_joint=int(success.sum()),
            net_at_least=int(success.sum() - direct.sum()),
            packed_only=int((success * (1 - direct)).sum()),
            direct_only_ceiling=int(((1 - success) * direct).sum()),
            interval_of_lower_comparison=np.percentile(
                replicates / n, [2.5, 97.5]
            ).tolist(),
            given=int(given.sum()),
            same_intersection=bool(np.all(success == given * (rank == 1))),
            any_reader_top_k={str(t): int((rank <= t).sum()) for t in (1, 2, 5, 10)},
            given_oracle_top_k={
                str(t): int(((rank <= t) * given).sum()) for t in (1, 2, 5, 10)
            },
        )
    return result


def main(pin):
    t = s.begin("diagnosis")
    rec = s.read("recount", pin)
    res = s.read("result", rec["result"])
    closed = s.read("sealed", res["sealed"])
    scores = s.read("rank", closed["rank"])
    data = measure(c.consume(s.W / "grade.jsonl.gz", res["ledger"]))
    for key, row in data.items():
        q = res["libraries"][key]["measures"]
        assert (q["direct"]["pairs"], q["joint"]["pairs"], q["correct"]["pairs"]) == (
            row["direct_ceiling"],
            row["packed_joint"],
            row["given"],
        )
    clocks = {
        k: sum(scores["clock_s"][name][k] for name in s.FAMILIES)
        for k in s.READERS[:-1]
    }
    s.publish(
        "diagnosis",
        t,
        s.bind(
            s.path("recount"),
            s.path("result"),
            s.path("sealed"),
            s.path("rank"),
            s.A / "diagnosis.md",
            s.R / "diagnosis.py",
        ),
        recount=pin,
        seed=SEED,
        draws=10000,
        seconds=clocks,
        observed=data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
