"""Rank distinct training photographs. Do not split copies of the same image."""

import sys
from . import study as s
from .study import old, c


def assign(rows):
    codes = [r["rgb"] for r in rows]
    keys = sorted(set(codes), key=lambda h: c.digest(str(s.SEED) + "/train/" + h))
    owner = {key: i % s.FOLDS for i, key in enumerate(keys)}
    return [owner[h] for h in codes]


def teacher(owner, arm):
    if arm not in s.EXPOSURE or not 0 <= owner < s.FOLDS:
        raise ValueError("Unknown teacher")
    return (owner + int(arm == "inside")) % s.FOLDS


def trainset(rows, owner, number):
    codes = {r["rgb"] for r, k in zip(rows, owner, strict=True) if k == number}
    active = [i for i, k in enumerate(owner) if k != number]
    assert all(rows[i]["rgb"] not in codes for i in active)
    return active


def register():
    reg, b = old.linked("source", s.SOURCE)
    rows = list(c.consume(old.LABELS, reg["training"]))
    assert len(rows) == reg["overlaps"]["train"]["admitted"] == 800
    owners = assign(rows)
    split = {}
    for i in range(s.FOLDS):
        fit = trainset(rows, owners, i)
        hold = sorted(set(range(len(rows))) - set(fit))
        assert 597 <= len(fit) <= 602
        split[str(i)] = dict(
            fit=len(fit),
            omitted=len(hold),
            distinct=len({rows[j]["rgb"] for j in hold}),
            fit_sha=s.signature(fit),
            omit_sha=s.signature(hold),
        )
    assert all(teacher(n, "outside") == n != teacher(n, "inside") for n in owners)
    return dict(
        n=len(rows),
        distinct=len(set(r["rgb"] for r in rows)),
        split=split,
        digest=s.signature(owners),
        seed=s.SEED,
    ), b


def main(protocol):
    t = s.begin("folds")
    assert protocol == s.PLAN
    stats, b = register()
    s.publish("folds", t, b | s.bind(s.R / "folds.py"), **stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
