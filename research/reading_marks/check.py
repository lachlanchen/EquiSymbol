"""Independent reconstruction, using raw answer coordinates and family weights."""

import sys
from collections import Counter
import numpy as np
from research.mixed_intervals.check import test_hit
from research.mixed_intervals import study as other
from . import grade, study as s
from .study import c


def intervals(family, correct, reported):
    names = sorted(set(family))
    weights = {name: i for i, name in enumerate(names)}
    indices = [weights[a] for a in family]
    D = len(names)
    # Per-query means of binary decisions in the four relevant positions.
    series = {}
    for k, v in correct.items():
        a = np.asarray(v).reshape(-1, 2, 2)
        series[k] = np.stack(
            [
                a.all((1, 2)),
                (a[:, 0, 0] + a[:, 1, 1]) / 2,
                (a[:, 0, 1] + a[:, 1, 0]) / 2,
                a.all(2).mean(1),
                a.mean((1, 2)),
            ],
            axis=1,
        )
    raw = np.concatenate([series["mixed"] - series[k] for k in reported], axis=1)
    gen = np.random.Generator(np.random.PCG64(30270634))
    samples = []
    for _ in range(100):
        choices = gen.choice(D, (100, D))
        counts = np.stack([np.bincount(cols, minlength=D) for cols in choices])[
            :, indices
        ]
        samples.append((counts @ raw) / counts.sum(1)[:, None])
    lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    drift = []
    for j, k in enumerate(reported):
        for t, label in enumerate(("all4", "drawing", "words", "both", "all")):
            estimate = reported[k][label]
            i = 5 * j + t
            assert estimate["gains"] == int((raw[:, i] > 0).sum()) and estimate[
                "losses"
            ] == int((raw[:, i] < 0).sum())
            drift.extend(
                [
                    abs(estimate["delta"] - raw[:, i].mean()),
                    abs(lo[i] - estimate["lower"]),
                    abs(hi[i] - estimate["upper"]),
                ]
            )
    assert max(drift) < 1.0e-12
    return dict(intervals=len(drift) // 3, max=float(max(drift)))


def main(pin):
    t, b = s.begin(
        "check",
        *grade.CODE,
        s.R / "check.py",
        other.R / "check.py",
        c.check(s.path("grade"), pin),
    )
    final = s.read("grade", pin)
    doc = s.read("emit", final["emit"])
    old, pages, outcomes, targets, reference = grade.archive(doc)
    marks = list(s.rows(final, grade.OUT))
    correct = {name: [] for name in ("words", "prior", "mixed", "read", "change")}
    stats = Counter()
    families = []
    for n, (given, history) in enumerate(zip(marks, old, strict=True)):
        families.append(given["family"])
        assert given["ordinal"] == n and history["family"] == given["family"]
        for j, choices in enumerate(given["hits"]):
            index = n * 2 + j // 2
            trial = outcomes[n * 4 + j]
            truth = targets[index]
            assert pages[index]["photo"] == trial["photo"] == truth["photo"]
            assert trial["j"] == j % 2 and truth["group"] == families[-1]
            for arm, x in choices.items():
                if arm in ("read", "change"):
                    y = history["hits"][j][arm]
                else:
                    answer = trial["arms"][arm]
                    y = test_hit(answer, pages[index], truth, j == 0 or j == 3)
                    stats[answer["status"]] += 1
                assert y == x
                correct[arm].append(int(x[0]))
    measured = intervals(families, correct, final["comparisons"])
    for k, line in correct.items():
        assert len(line) == 1352
        actual = final["sections"]["all"]["arms"][k]
        assert actual["all"] == sum(line)
        assert actual["drawing"] == sum(line[::4]) + sum(line[3::4])
        assert actual["words"] == sum(line[1::4]) + sum(line[2::4])
        assert actual["both"] == sum(
            i * j for i, j in zip(line[::2], line[1::2], strict=True)
        )
        assert actual["all4"] == sum(
            all(line[k : k + 4]) for k in range(0, len(line), 4)
        )
    assert (
        len(set(families)) == 307
        and measured["intervals"] == 20
        and stats.total() == 4056
    )
    print(stats, measured, flush=True)
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        reference=final["previous"],
        statuses=stats,
        recount=sum(map(len, correct.values())),
        eligible=final["eligible"],
        **measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
