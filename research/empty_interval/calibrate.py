"""Fit two deterministic cutoffs to the same camera and calibration pictures."""

import sys
from collections import Counter
import math
from research.ink_span.grade import column_ids, bounds, locate, exact
from . import study as n, seal, write
from .study import c, s


def exposures(rows):
    counts = Counter()
    for r in rows:
        overlap = r["overlap"]
        counts.update(k for k, v in overlap.items() if v)
        counts["any"] += any(overlap.values())
        counts["any_train"] += any(
            v for k, v in overlap.items() if k.startswith("earlier_train_")
        )
    return dict(counts)


def hit(row, answer, page, marks):
    """Compare every ink column at exactly the annotated site in the source."""
    if row["absent"] or page is None:
        return False, False
    visible = column_ids(page)
    candidates = []
    for lo, hi in row["sites"]:
        a = [m for m in marks if m.role == 1 and lo <= m.offset < hi]
        if not 0 < len(a) <= 128:
            continue
        left = bounds(visible, *a[0].box)[0]
        right = bounds(visible, *a[-1].box)[1]
        if left < right:
            candidates.append((left, right))
    ok, possible = exact(
        candidates, locate(visible, answer.get("passage", [])), answer.get("span")
    )
    assert not ok or answer["status"] == "complete"
    return bool(ok), bool(possible)


def score(d, rows):
    ledger, _ = write.artifacts(d["stage"])
    outputs = c.consume(ledger, d["ledger"])
    cal = d["split"] == "calibration"
    for actor in ("new",) if cal else ("original", "new"):
        for idx, (key, page, marks) in enumerate(write.photos(rows)):
            row = rows[idx // 2]
            proposal = next(outputs)
            assert proposal["model"] == actor and all(
                proposal[k] == v for k, v in key.items()
            )
            a = proposal["answer"]
            yes, possible = hit(row, a, page, marks)
            yield dict(
                id=row["id"],
                group=row["group"],
                print=idx % 2,
                model=actor,
                absent=row["absent"],
                match=yes,
                possible=possible,
                training_overlap=any(
                    v
                    for k, v in row["overlap"].items()
                    if k.startswith("earlier_train_")
                ),
                actions=proposal["actions"],
                stats=proposal["scores"],
                valid=a["status"] == "complete",
            )
    assert next(outputs, None) is None


def choose(rows, k):
    p = sum(not r["absent"] for r in rows)
    a = len(rows) - p
    assert p > 0 and a > 0
    values = sorted({r["stats"][k] for r in rows if r["valid"]})
    if not values:
        raise ArithmeticError("No readable calibration page")
    best = None
    for z in [math.nextafter(values[0], -math.inf), *values]:
        assert math.isfinite(z)
        right = silent = issued = 0
        for r in rows:
            if not r["valid"]:
                continue
            if r["stats"][k] > z:
                right += int(r["match"] and not r["absent"])
                issued += 1
            else:
                silent += int(r["absent"])
        key = (right * a + silent * p, right, -z)
        if best is None or key > best[0]:
            best = (
                key,
                dict(
                    threshold=z,
                    present=p,
                    absent=a,
                    correct=right,
                    refused=silent,
                    balanced=key[0] / (2 * p * a),
                    issued=issued,
                    trials=len(values) + 1,
                ),
            )
    return best[1]


def main(pin):
    t, b = n.begin(
        "thresholds",
        *seal.paths(),
        n.R / "calibrate.py",
        s.R / "grade.py",
        n.path("pictures"),
    )
    d = n.read("pictures", pin)
    assert d["split"] == "calibration"
    checks = seal.check(d)
    meta = n.read("roster", d["roster"])
    cal = write.book("calibration", meta)
    assert meta["qualified"]
    verdicts = list(score(d, cal))
    assert len(verdicts) == len(cal) * 2
    methods = {k: choose(verdicts, k) for k in ("confidence", "empty")}
    limits = {k: v["threshold"] for k, v in methods.items()}
    eligible = all(min(v["present"], v["absent"]) >= 128 for v in methods.values())
    out = c.rows(n.W / "tuning.gz", verdicts)
    print("thresholds", methods, "qualified", eligible, flush=True)
    fit = n.read("fit", d["fit"])
    n.emit(
        "thresholds",
        t,
        b,
        pictures=pin,
        fit=d["fit"],
        state=fit["state"],
        total=fit["total"],
        checks=checks,
        history=exposures(cal),
        stats=methods,
        thresholds=limits,
        choices=out,
        qualified=eligible,
        development_joined=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
