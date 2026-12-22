"""Only complete signed response sets can be joined to the location proxy."""

from __future__ import annotations
from collections import defaultdict
from itertools import product
import sys

import numpy as np
from research.word_binding import result as prior, score
from research.printed_address.result import evaluate
from . import seal, study as s
from .study import base, c

LEDGER = "credit.jsonl.gz"
GROUPS = {"all": 1584, "narrow": 1159, "short": 608, "unseen": 247}
COMPARE = tuple(k for k in s.ALL if k != "separation") + ("prior",)
RUN = tuple(map(str, s.SEEDS))
AXIS = tuple(product((*RUN, "mean"), COMPARE, score.METRICS))


def access(pin):
    sealed, b = s.read("seal", pin)
    assert sealed["passed"] and sealed["counts"]["decisions"] == 1584 * 27
    new, bindings = seal.check(sealed["emit"])
    old, check = base.read("recount", s.SCORED)
    assert old["passed"] and sealed["previous"] == s.SCORED
    complete, full = base.read("result", old["result"])
    _, external, refs, _, _ = prior.access(complete["seal"], complete["previous"])
    earlier = list(c.consume(base.W / prior.LEDGER, complete["ledger"]))
    return (
        list(seal.entries(new)),
        refs,
        earlier,
        b | bindings | check | full | external,
    )


def credit(row, ref, old):
    assert row["id"] == ref["id"] and row["rgb"] == ref["rgb"] == old["image"]
    assert ref["ordinal"] == row["ordinal"] == old["ordinal"]
    z = {}
    for key, ink in row["arms"].items():
        stopped = ink["stop"] == "end"
        valid = stopped and base.pages.text(ink["reading"]) == ref["name"]
        z[key] = score.outcome(evaluate(ink, ref, valid)["iou"], valid, stopped)
    z["prior"] = old["views"]["intact"]["selection"]
    return dict(
        ordinal=row["ordinal"],
        image=row["rgb"],
        narrow=old["narrow"],
        short=old["short"],
        unseen=old["unseen"],
        outcomes=z,
    )


def groups(ledger):
    out = {}
    for g, total in GROUPS.items():
        chosen = [v for v in ledger if g == "all" or v[g]]
        assert len(chosen) == total
        stats = {
            k: score.counts([v["outcomes"][k] for v in chosen])
            for k in chosen[0]["outcomes"]
        }
        out[g] = dict(n=total, images=len(set(v["image"] for v in chosen)), arms=stats)
    ref = out["all"]["arms"]["prior"]
    assert out["all"]["images"] == 1349 and (ref["hit"], ref["joint"]) == (908, 632)
    return out


def pairs(records, refs):
    p = base.pages.pairs(refs)
    assert len(p) == 159
    ans = {}
    for key in records[0]["arms"]:

        def hit(i, j, name=key):
            return evaluate(records[i]["arms"][name], refs[j], False)["hit"]

        ans[key] = dict(
            both=sum(hit(i, i) and hit(j, j) for i, j in p),
            reversed=sum(hit(i, j) and hit(j, i) for i, j in p),
        )
    return dict(n=len(p), arms=ans)


def differences(row):
    y = row["outcomes"]

    def diff(k, a, u):
        left = y[k + "/separation"]
        right = y["prior" if a == "prior" else k + "/" + a]
        return float(left[u]) - float(right[u])

    return [
        diff(k, a, u) if k != "mean" else sum(diff(i, a, u) for i in RUN) / len(RUN)
        for k, a, u in AXIS
    ]


def intervals(rows, draws=10000):
    groups = defaultdict(list)
    for j, item in enumerate(rows):
        groups[item["image"]].append(j)
    y = np.array([differences(v) for v in rows])
    by_group = np.asarray([y[ix].sum(axis=0) for ix in groups.values()])
    count = np.asarray([len(ix) for ix in groups.values()])
    rng = np.random.Generator(np.random.PCG64(s.SEEDS[0]))
    means = []
    for offset in range(0, draws, 128):
        block = rng.integers(len(count), size=(min(128, draws - offset), len(count)))
        weights = np.stack(
            [np.bincount(q, minlength=len(count)) for q in block]
        ).astype(float)
        means.append((weights @ by_group) / (weights @ count)[:, None])
    low, high = np.percentile(np.vstack(means), [2.5, 97.5], axis=0)
    return {
        "/".join(key): dict(
            delta=y[:, j].mean().item(),
            low=low[j].item(),
            high=high[j].item(),
            wins=int((y[:, j] > 0).sum()),
            losses=int((y[:, j] < 0).sum()),
        )
        for j, key in enumerate(AXIS)
    }


def gates(stats, ci, count):
    def local(k):
        return all(
            ci[f"{k}/{a}/{metric}"]["low"] > 0
            for a in ("marks", "photograph", "rotated")
            for metric in ("hit", "joint")
        )

    first = stats["all"]["arms"][RUN[0] + "/separation"]
    return dict(
        local=local("mean"),
        law=local("mean")
        and all(
            ci["mean/" + a + "/hit"]["low"] > 0
            for a in ("interior", "neighbourhood", "difference")
        ),
        first_local=local(RUN[0]),
        ahead=first["hit"] > 908 and first["joint"] > 632,
        size=count["total"] * 100 < count["full"],
    )


def sizes():
    prior = c.read(
        base.path("product"),
        "08314a44c29b5d9803909bdd397a7cc7ec500ee1cce176c97b4686cec39528aa",
    )
    b = prior["model"]
    a = c.read(s.path("fit"))["fits"][RUN[0]]["separation"]["parameters"]
    u = c.read(s.path("observe"))["field"]["parameters"]
    parts = dict(b["components"], choice=a, scene=u)
    return dict(
        components=parts,
        total=sum(parts.values()),
        full=b["original"],
        ratio=b["original"] / sum(parts.values()),
    )


def main(pin):
    t = s.start("result", False)
    rows, refs, old, b = access(pin)
    b |= s.bind(
        s.R / "result.py",
        base.R / "score.py",
        base.R / "result.py",
        base.path("product"),
    )
    ledger = [credit(r, ref, v) for r, ref, v in zip(rows, refs, old, strict=True)]
    stats = groups(ledger)
    comp = intervals(ledger)
    paired = pairs(rows, refs)
    params = sizes()
    rules = gates(stats, comp, params)
    print(rules, stats["all"]["arms"][RUN[0] + "/separation"], flush=True)
    key = c.rows(s.W / LEDGER, ledger)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        ledger=key,
        groups=stats,
        pairs=paired,
        contrasts=comp,
        decisions=rules,
        parameters=params,
        draws=10000,
        seed=s.SEEDS[0],
        serving_required=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
