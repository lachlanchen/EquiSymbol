"""Count agreement in tenths before taking signs. Keep the original MMF values."""

import sys
from research.visual_dialogue import common as c
from . import assess as a, study as s


def consensus(score):
    n = score["matched"]
    if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 10:
        raise ValueError("Expected zero to ten votes")
    tenths = min(3 * n, 10)
    points = tenths if score["usable"] else 0
    if (
        abs(10 * score["mmf"] - tenths) > 1e-12
        or abs(10 * score["primary"] - points) > 1e-12
    ):
        raise ValueError("Archived credit disagrees with vote count")
    return points


def correct(records, previous):
    rows = []
    for src in records:
        scores = {}
        for arm, view in a.KEYS:
            old = src["scores"][arm][view]
            scores.setdefault(arm, {})[view] = dict(old, primary=consensus(old) / 10)
        rows.append(dict(src, scores=scores))
    report = a.summary(rows)
    assert report["questions"] == previous["questions"]
    assert report["photos"] == previous["photos"]
    for arm, view in a.KEYS:
        old = previous["metrics"][arm][view]
        cur = report["metrics"][arm][view]
        assert abs(old["mean"] - cur["mean"]) < 1e-13
        assert dict(old, mean=cur["mean"]) == cur
    changes = {}
    for key, q in report["paired"].items():
        old = previous["paired"][key]
        for k in ("mean", "lower", "upper"):
            assert abs(old[k] - q[k]) < 1e-13
        w = old["wins"] - q["wins"]
        lost = old["losses"] - q["losses"]
        assert min(w, lost) >= 0 and q["ties"] == old["ties"] + w + lost
        changes[key] = dict(wins_to_ties=w, losses_to_ties=lost)
    return report, changes


def main(pin):
    start = s.begin("result", cuda=False)
    file = s.path("mmf-order")
    initial = c.read(file, pin)
    c.verify(initial["bindings"])
    assert (
        initial["stage"] == "result"
        and initial["bindings"][str(s.A / "protocol.md")] == s.PLAN
    )
    sealed = s.read("sealed", initial["sealed"])
    assert sealed["cases"] == 53084
    assert initial["clean"] == initial["transfer"]
    parts = list(c.consume(a.LEDGER, initial["files"][a.LEDGER.name]))
    assert len(parts) == s.N and all(
        r["clean"] and r["row"] == i for i, r in enumerate(parts)
    )
    table, order = correct(parts, initial["transfer"])
    decision = a.decision(table, initial["retention"])
    assert decision == initial["decision"]
    fields = {
        k: initial[k]
        for k in ("sealed", "files", "retention", "earlier", "seed", "draws")
    }
    bound = initial["bindings"] | c.pins([s.R / "tenths.py", file])
    s.publish(
        "result",
        start,
        bound,
        **fields,
        transfer=table,
        clean=table,
        decision=decision,
        correction=dict(
            first=pin,
            cost_before=initial["cost"],
            comparison_order=order,
            method="Count in tenths before comparing. Preserve raw scores, outputs and earlier tasks.",
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
