"""Open answer addresses after both readers are committed, preserving the pairing."""

from collections import Counter
from itertools import product
import sys

import numpy as np

from research.visual_dialogue import common as c
from research.twin_print import draw
from . import study as s

COMPARISONS = (
    ("flow_plane", "raw_plane"),
    ("flow_plane", "raw_original"),
    ("flow_plane", "flow_original"),
    ("flow_plane", "shortest"),
    ("flow_original", "raw_original"),
    ("raw_plane", "raw_original"),
    ("flow_plane", "no_question"),
    ("flow_plane", "no_passage"),
)
COUNTS = (
    "fixed_cells",
    "proportional",
    "grid_pair",
    "proportional_pair",
    "both_prints",
    "passage",
)


def decode(row, target):
    text = "".join((row["answer"] or "").split())
    gold = {"".join(d["text"].split()) for d in target["gold"]}
    assert gold and "" not in gold
    natural = row["stop"] in c.STOP
    exact = row["clear"] and row["size"] <= 128 and natural and text in gold
    fragment = row["clear"] and text not in gold and any(text in a for a in gold)
    return dict(
        exact=exact,
        fragment=fragment,
        clear=row["clear"],
        stopped=natural,
        cap=not natural,
        large=row["size"] > 128,
        steps=row["steps"],
    )


def evaluate(sample):
    keys = list(c.consume(s.GOLD, sample["files"]["references"]))
    assert len(keys) == sample["panels"]
    stats = Counter()
    index = {}
    for r in c.consume(s.LEDGER, sample["responses"]):
        i = r["article"]
        pair = keys[i]
        assert (i, r["id"], r["edition"]) == (
            pair["article"],
            pair["id"],
            pair["edition"],
        )
        k = i, r["mode"], r["question"], r["layout"]
        if k in index:
            raise ValueError("Duplicate")
        index[k] = decode(r, pair["addresses"][r["question"]])
        stats[(r["mode"], r["layout"])] += 1
    assert len(index) == len(keys) * 28
    return keys, index


def counts(v):
    # axes: passage, question, layout
    return np.stack(
        [
            v[:, :, 0].sum(1),
            v[:, :, 1].sum(1),
            v[:, :, 0].all(1),
            v[:, :, 1].all(1),
            v.all(2).sum(1),
            v.all((1, 2)),
        ],
        axis=1,
    ).astype(np.int64)


def bootstrap(u, v, scale, w):
    delta = u - v
    a, b = np.percentile((w @ delta.astype(float)) / scale, (2.5, 97.5), axis=0)
    return {
        k: dict(
            n=int(scale[j]),
            difference=float(delta[:, j].sum() / scale[j]),
            positive=int(np.clip(delta[:, j], 0, None).sum()),
            negative=int(np.clip(-delta[:, j], 0, None).sum()),
            ci=[float(a[j]), float(b[j])],
        )
        for j, k in enumerate(COUNTS)
    }


def card(n, acc, pair):
    own = acc["flow_plane"]
    amin = own["proportional"] >= 2 * n * (3 / 8)
    photo = own["per_print"]["proportional"]
    off = max(
        acc[m][face] for m in ("no_question", "no_passage") for face in draw.LAYOUTS
    )
    gone = max(acc[m]["proportional"] for m in ("no_question", "no_passage"))
    ok = dict(
        layout=pair["flow_plane-raw_plane"]["passage"]["ci"][0] > 0,
        passage=8 * own["passage"] >= n,
        proportional_pair=4 * own["proportional_pair"] >= n,
        proportional=bool(amin),
        clear=4 * photo["clear"] >= 6 * n,
        erasures=16 * off <= 2 * n,
        gap=4 * (own["proportional"] - gone) >= 2 * n,
    )
    extra = {
        k: pair["flow_plane-" + k]["passage"]["ci"][0] > 0
        for k in ("flow_original", "raw_original")
    }
    return dict(
        criteria=ok,
        usable_transfer=all(ok.values()),
        added=extra,
        recommend=all(ok.values()) and all(extra.values()),
    )


def results(keys, table):
    n = len(keys)
    draws = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(10000, n))
    w = np.array([np.bincount(d, minlength=n) for d in draws])
    scale = n * np.array([2, 2, 1, 1, 2, 1])
    total = {}
    matrices = {}
    works = {}
    outcomes = {}
    for m in s.ALL:
        raw = [
            table[i, m, q, face]
            for i, q, face in product(range(n), range(2), draw.LAYOUTS)
        ]
        x = np.array([d["exact"] for d in raw]).reshape(n, 2, 2)
        outcomes[m] = x
        mat = matrices[m] = counts(x)
        total[m] = {tag: int(v) for tag, v in zip(COUNTS, mat.sum(0), strict=True)}
        per_print = {}
        for u, face in enumerate(draw.LAYOUTS):
            score = Counter()
            for r in raw[u::2]:
                score.update(r)
            per_print[face] = dict(score)
        total[m]["per_print"] = per_print
        for name in sorted({r["edition"] for r in keys}):
            members = [i for i, r in enumerate(keys) if r["edition"] == name]
            sub = works.setdefault(name, dict(n=len(members)))
            sub[m] = dict(zip(COUNTS, map(int, mat[members].sum(0))))
    pairs = {}
    for a, b in COMPARISONS:
        contrast = pairs[a + "-" + b] = bootstrap(matrices[a], matrices[b], scale, w)
        for u, f in enumerate(draw.LAYOUTS):
            va = outcomes[a][:, :, u]
            vb = outcomes[b][:, :, u]
            contrast[f]["positive"] = int((va & ~vb).sum())
            contrast[f]["negative"] = int((vb & ~va).sum())
        v = outcomes[a].all(2)
        h = outcomes[b].all(2)
        contrast["both_prints"].update(
            positive=int((v & ~h).sum()), negative=int((h & ~v).sum())
        )
    interaction = bootstrap(
        matrices["flow_plane"] - matrices["raw_plane"],
        matrices["flow_original"] - matrices["raw_original"],
        scale,
        w,
    )
    return dict(
        n=n,
        counts=total,
        works=works,
        paired=pairs,
        interaction=interaction,
        assessment=card(n, total, pairs),
        draws=len(w),
        seed=s.SEED,
    )


def main(pin):
    tick = s.begin("result")
    seal = s.read("sealed", pin)
    assert (
        seal["closed"]
        and seal["records"] == 28 * seal["panels"]
        and not seal["labels_read"]
    )
    sample = s.read("reserve", seal["reserve"])
    assert sample["panels"] == seal["panels"] and sample["admitted"]
    b = seal["bindings"] | s.bind(s.path("sealed"), s.R / "grade.py")
    keys, tab = evaluate(dict(sample, responses=seal["ledger"]))
    r = results(keys, tab)
    s.publish("result", tick, b, sealed=pin, **r)


if __name__ == "__main__":
    main(*sys.argv[1:])
