"""Replay the new choices in order before the answer grades are visible."""

import sys
import torch
from collections import Counter
from itertools import groupby

from equisymbol.reading_prior import Prefix
from equisymbol.conditional_reader import score
from research.conditional_reading import seal
from research.question_policy import fit, routes
from . import study as s
from .study import c

RECORDS = "decisions.jsonl.gz"
MODES = ("balanced", "pooled", "other")


def follow(rows, balanced, pooled):
    by = {}
    for row in rows:
        values = by.setdefault(routes.endpoint(row), [])
        assert len(values) == row["turn"]
        values.append(row["score"])
    donor = seal.stars(by)
    for row in rows:
        index = row["index"]
        if index is None or index == 1:
            own = Prefix()
            other = Prefix()
            previous = [False] * 3
        action = dict(
            panel=row["panel"],
            i=row["i"],
            turn=row["turn"],
            register=row.get("register"),
        )
        if row["missing"]:
            assert index is None
            yield dict(**action, mean=None, control=None, **dict.fromkeys(MODES))
            continue
        signals = by[donor[routes.endpoint(row)]]
        own = own.see(row["score"])
        other = other.see(signals[min(len(signals) - 1, row["turn"])])
        assert int(index) == own.size and row["own"]["motion"] == own.conversation(0.0)
        choice = [
            own.conversation(balanced),
            own.conversation(pooled),
            other.conversation(balanced),
        ]
        now = {
            k: dict(motion=x, entered=x and not prev)
            for k, x, prev in zip(MODES, choice, previous, strict=True)
        }
        yield dict(**action, mean=own.mean, control=other.mean, **now)
        previous = choice


@torch.inference_mode()
def main(pin):
    tic, b = s.begin(
        "decisions",
        s.R / "route.py",
        s.R / "calibrate.py",
        c.check(s.path("fit"), pin),
        c.check(s.policy.path("routes"), s.ROUTES),
        c.check(s.policy.path("verify"), s.VERIFY),
        s.policy.R / "routes.py",
        s.E / "conditional_reader.py",
        s.policy.R / "fit.py",
        s.old.R / "seal.py",
        s.old.R / "emit.py",
    )
    torch.set_num_threads(1)
    tuned = s.read("fit", pin)
    cuts = {k: tuned["choice"][k]["threshold"] for k in ("balanced", "pooled")}
    status = s.policy.read("verify", s.VERIFY)
    assert status["routes"] == s.ROUTES and status["verified"]
    doc = s.policy.read("routes", s.ROUTES)
    assert doc["fit"] == s.TRAIN == tuned["selector"]
    sealed = list(s.policy.rows(doc, routes.OUTPUT))
    net = fit.restore(s.policy.read("fit", s.TRAIN))
    answer = list(follow(sealed, **cuts))
    seen = Counter()
    fresh = {}
    for (tag, g), items in groupby(sealed, key=routes.endpoint):
        entry = fresh[tag, g] = [k["score"] for k in items]
        assert entry
    assert sum(map(len, fresh.values())) == len(sealed) == 10379
    partner = routes.e.cycle(fresh)
    for (source, keys), row, chosen in zip(routes.clean(), sealed, answer, strict=True):
        assert all(row[k] == v for k, v in source.items())
        if row["index"] in (None, 1):
            acc = [0.0, 0.0]
            last = dict.fromkeys(MODES, False)
        if row["missing"]:
            assert all(chosen[k] is None for k in MODES) and keys is None
            seen["missing"] += 1
            continue
        value = score(net, keys, row["marks"])
        assert value == row["score"]
        donor = fresh[partner[routes.endpoint(row)]]
        acc[0] += value
        acc[1] += donor[min(len(donor) - 1, row["turn"])]
        for k in MODES:
            v = acc[int(k == "other")] / row["index"]
            take = v > cuts["pooled" if k == "pooled" else "balanced"]
            assert v == chosen["control" if k == "other" else "mean"]
            assert chosen[k] == dict(motion=take, entered=take and not last[k])
            last[k] = take
            seen[k] += int(take)
        seen["read"] += 1
    assert seen["read"] == 10303 and seen["missing"] == 76
    code = c.rows(s.W / RECORDS, answer)
    assert list(c.consume(s.W / RECORDS, code)) == answer
    s.finish(
        "decisions",
        tic,
        b,
        fit=pin,
        boundaries=cuts,
        verified=True,
        records=len(answer),
        counts=dict(seen),
        files={RECORDS: code},
    )


if __name__ == "__main__":
    main(sys.argv[1])
