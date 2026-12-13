"""Scalar tie, margin and paired checks using the original contextual output rows."""

import gzip
import json
import math
import sys
from fractions import Fraction
import numpy as np
from research.grade_stream_bound_context import D, fit, run, old, RESULT
from research.stream_context_material import sha, read, write, paths


def records(path, receipt):
    if sha(path) != read(receipt)["archive"]:
        raise ValueError("Invalid raw scores")
    with gzip.open(path) as f:
        for l in f:
            yield json.loads(l)


def winner(row, weights):
    f = row["factors"]
    # Exact arithmetic on the stored binary64 score terms.
    a, b = map(Fraction, weights)
    z = [
        Fraction(v) + a * Fraction(l) + b * Fraction(r)
        for v, l, r in zip(f["vision"], f["given_left"], f["given_right"], strict=True)
    ]
    idx = max(range(len(z)), key=z.__getitem__)
    return f["chars"][idx], max(z), z.count(max(z))


def review(pin):
    if not __debug__ or sha(RESULT) != pin:
        raise ValueError("Must supply independent grade")
    goal = read(RESULT)
    if sha(run.FREEZE) != goal["freeze"]:
        raise ValueError("Wrong freeze")
    book, _, key = paths("test")
    assert sha(key) == read(book)["references"]
    w = read(run.FREEZE)["weights"]
    w_prior = read(old.FIT)["weights"]
    samples = read(key)
    axes = ["short", "prior", "visual", "prefix", "other_text", "other_image", "causal"]
    paired = []
    gaps = []
    top2 = 0
    absolute = 0
    for k, (src, a, b, c) in enumerate(
        zip(
            samples,
            records(run.raw("test"), run.FREEZE),
            records(fit.raw("test"), fit.FREEZE),
            records(D / "test-scores.jsonl.gz", old.SEALED),
            strict=True,
        )
    ):
        assert a["ordinal"] == b["ordinal"] == c["ordinal"] == k
        correct = src["head"]
        answers = {}
        for j in ["original", "other_text", "other_image"]:
            u = a[j]
            assert u["wire"] == b[j]["wire"] == c[j]["wire"]
            f = u["factors"]
            assert len(set(f["chars"])) == 64
            v = b[j]["factors"]
            assert v["chars"] == f["chars"][: len(v["chars"])]
            pred, best, n = winner(u, w["full"])
            top2 += int(n > 1)
            assert pred == u["decisions"]["full"]
            assert (best > Fraction(f["outside"])) == u["check"]["strict"]
            if j == "original":
                if best > Fraction(f["outside"]):
                    gaps.append(float(best - Fraction(f["outside"])))
                answers.update(
                    full=pred,
                    visual=f["chars"][0],
                    prefix=f["next_char"],
                    causal=winner(u, w["causal"])[0],
                    short=winner(b[j], w["full"])[0],
                    prior=winner(c[j], w_prior["full"])[0],
                )
            else:
                answers[j] = pred
        absolute += int(answers["full"] == correct)
        paired.append([int(answers["full"] == correct) - int(answers[s] == correct) for s in axes])
    assert absolute == goal["correct"]["full"] and len(gaps) == goal["certified"]["original"]
    pos, grp = np.unique([r["head"] for r in samples], return_inverse=True)
    assert len(pos) == goal["types"]
    d = np.array(paired)
    t = np.zeros((len(pos), len(axes)), dtype=int)
    np.add.at(t, grp, d)
    count = np.bincount(grp)
    rng = np.random.default_rng(615930)
    intervals = {}
    for k, s in enumerate(axes):
        rng = np.random.default_rng(615930)
        idx = rng.integers(len(pos), size=(10000, len(pos)))
        hz = t[:, k][idx].sum(1) / count[idx].sum(1)
        lo, hi = map(float, np.percentile(hz, [2.5, 97.5]))
        claim = {"short": goal["gain_over_shortlist"], "prior": goal["to_prior"], **goal["contrasts"]}[s]
        assert [lo, hi] == claim["interval"] and abs(d[:, k].mean() - claim["delta"]) < 1e-15
        assert (
            int((d[:, k] == 1).sum()) == claim["gains"] and int((d[:, k] == -1).sum()) == claim["losses"]
        )
        intervals[s] = [lo, hi]
    assert all(math.isfinite(v) for v in gaps)
    path = RESULT.with_name("recount.json")
    if path.exists():
        raise FileExistsError(path)
    write(
        path,
        dict(
            grade=pin,
            code=sha(__file__),
            n=len(samples),
            correct=absolute,
            intervals=intervals,
            complete=len(gaps),
            ties_in_three_conditions=top2,
            min_positive=min(gaps),
            survive_2e=sum(v > 2 * 2e-4 for v in gaps),
            assumed_error=2e-4,
        ),
    )
    print(sha(path), len(gaps), top2, min(gaps), sum(v > 4e-4 for v in gaps))


if __name__ == "__main__":
    review(*sys.argv[1:])
