"""Two answers in both prints, with one paired draw of the passages per replicate."""

from collections import Counter
from itertools import product
import sys
import numpy as np

from research.novel_pages import grade as old
from research.twin_print.draw import LAYOUTS
from . import study as s
from .study import c

SEED = 1261229
DRAWS = 10000
ERASED = ("no_question", "no_passage")
VERSUS = (("mean", "plane"), ("tilt", "plane"), ("tilt", "mean"))


def clean(t):
    return "".join((t or "").split())


def evaluate(d, closed):
    if not closed["closed"] or closed["labels_read"]:
        raise ValueError("An output is still open")
    n = d["passages"]
    references = list(c.consume(s.KEYS, d["files"][s.KEYS.name]))
    assert len(references) == n == closed["passages"]
    assert len({r["id"] for r in references}) == n
    cells = {}
    for r in c.consume(s.LEDGER, closed["ledger"]):
        i, q = r["index"], r["question"]
        key = references[i]
        assert i + 192 == r["article"] == key["article"]
        assert key["id"] == r["id"] and key["edition"] == r["edition"]
        target = key["addresses"][q]
        slot = (r["arm"], r["mode"], i, q, r["layout"])
        assert slot not in cells
        a = old.decode(r, target)
        form = clean(r["answer"])
        peers = {clean(j["text"]) for j in target["gold"]}
        a.update(
            response=form,
            extra=bool(
                a["clear"] and form not in peers and any(v in form for v in peers)
            ),
        )
        cells[slot] = a
    assert len(cells) == closed["records"] == len(s.ARMS) * (4 * n + 512)
    return [p["edition"] for p in references], cells


def summarize(books, rows, arm, mode):
    n = len(books) if mode == "normal" else 64
    entries = [
        rows[arm, mode, i, q, f] for i, q, f in product(range(n), (0, 1), LAYOUTS)
    ]
    ok = np.array([r["exact"] for r in entries], dtype=bool).reshape(n, 2, 2)
    matrix = old.counts(ok)

    def count(a):
        return dict(zip(old.COUNTS, map(int, a.sum(0)), strict=True))

    by_book = {}
    for k in sorted(set(books[:n])):
        indices = [i for i, x in enumerate(books[:n]) if x == k]
        by_book[k] = dict(passages=len(indices), **count(matrix[indices]))
    errors = {}
    for f in LAYOUTS:
        detail = Counter()
        for i in range(n):
            pair = [rows[arm, mode, i, q, f] for q in (0, 1)]
            for r in pair:
                detail.update({k: int(v) for k, v in r.items() if k != "response"})
            detail["repeated"] += int(
                bool(pair[0]["response"]) and pair[0]["response"] == pair[1]["response"]
            )
        assert (detail["stopped"] + detail["cap"]) == 2 * n
        errors[f] = dict(detail)
    return dict(n=n, counts=count(matrix), by_book=by_book, records=errors), ok, matrix


def decide(n, score, paired):
    primary = {
        a: paired["tilt-" + a]["passage"]["ci"][0] > 0 for a in ("mean", "plane")
    }
    eligible = {}
    for k in s.FITS:
        outcome = score[k]
        contrast = paired[k + "-plane"]
        conditions = dict(
            improvement=contrast["passage"]["ci"][0] > 0,
            proportional=outcome["normal"]["counts"]["proportional_pair"] * 4 >= n,
            square_limit=contrast["grid_pair"]["ci"][0] > -0.03,
            proportional_limit=contrast["proportional_pair"]["ci"][0] > -0.03,
            erasures=all(
                outcome[m]["counts"][f] <= 16 for f in LAYOUTS for m in ERASED
            ),
        )
        eligible[k] = dict(criteria=conditions, passed=all(conditions.values()))
    wanted = "plane"
    if eligible["mean"]["passed"]:
        wanted = "mean"
    if eligible["tilt"]["passed"] and (wanted == "plane" or all(primary.values())):
        wanted = "tilt"
    return dict(
        primary=primary,
        passed=all(primary.values()),
        eligibility=eligible,
        local=wanted,
    )


def analysis(books, cells):
    n = len(books)
    scores = {}
    samples = {}
    per = {}
    for arm in s.ARMS:
        scores[arm] = {}
        for mode in ("normal", *ERASED):
            y, z, h = summarize(books, cells, arm, mode)
            scores[arm][mode] = y
            if mode == "normal":
                samples[arm] = z
                per[arm] = h
    weights = np.array(
        [
            np.bincount(x, minlength=n)
            for x in np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
        ]
    )
    scale = n * np.array([2, 2, 1, 1, 2, 1])
    paired = {}
    for a, b in VERSUS:
        item = paired[a + "-" + b] = old.bootstrap(per[a], per[b], scale, weights)
        u, v = samples[a], samples[b]
        for name, x, y in (
            (LAYOUTS[0], u[:, :, 0], v[:, :, 0]),
            (LAYOUTS[1], u[:, :, 1], v[:, :, 1]),
            ("both_prints", u.all(2), v.all(2)),
        ):
            item[name].update(
                positive=int((x & ~y).sum()), negative=int((y & ~x).sum())
            )
        for m, entry in item.items():
            assert np.isclose(
                entry["difference"],
                (entry["positive"] - entry["negative"]) / entry["n"],
            )
    return dict(
        passages=n,
        seed=SEED,
        draws=DRAWS,
        results=scores,
        comparisons=paired,
        decision=decide(n, scores, paired),
    )


def main(seal):
    start = s.begin("result")
    closed = s.read("sealed", seal)
    meta = s.read("data", closed["data"])
    bound = closed["bindings"] | s.bind(
        s.path("sealed"), s.R / "grade.py", "research/novel_pages/grade.py"
    )
    books, cells = evaluate(meta, closed)
    s.publish("result", start, bound, sealed=seal, **analysis(books, cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
