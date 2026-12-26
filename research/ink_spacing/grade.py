"""One official reference per document. Never attribute shared-model costs to positions alone."""

from collections import Counter
import sys
import numpy as np

from research.visual_dialogue import common as c, grade as metric
from . import study as s, project, seal

SCORES = s.W / "scores.jsonl.gz"
SEED = 1200481


def originals():
    record = c.closed("panel.json", s.PANEL)
    cases = c.roster(s.PANEL)
    truth = c.consume(
        c.W / "references.jsonl.gz", record["private"]["references.jsonl.gz"]
    )
    for case, ref in zip(cases, truth, strict=True):
        assert ref["id"] == case["id"]
        if case["task"] == "wmt22":
            (answer,) = ref["answers"]
            yield case, answer


def scores(frozen):
    assert frozen["total"] == s.TOTAL
    gen = s.read("write", frozen["write"])
    assert gen["data"] == frozen["data"]
    data = s.read("data", gen["data"])
    with project.Cache(data) as cache:
        ledger = list(c.consume(seal.LEDGER, frozen["ledger"]))
        assert ledger == list(seal.walk(gen, cache))
        assert len(ledger) == s.TOTAL
        for i, (turn, (case, target)) in enumerate(
            zip(cache.turns, originals(), strict=True)
        ):
            assert turn["id"] == case["id"] and i == turn["row"]
            by = {}
            for j, key in enumerate(s.VIEWS):
                item = ledger[len(s.VIEWS) * i + j]
                assert item["id"] == case["id"] and item["view"] == key
                q = metric.rate(item["record"], case, [target])
                by[key] = dict(q, positions=turn["images"][key]["n"], prompt=item["n"])
            yield dict(
                id=turn["id"],
                family=turn["family"],
                subset=turn["subset"],
                genre=turn["genre"],
                answers=by,
            )


def estimate(rows):
    table = np.array(
        [[r["answers"][k]["score"] for k in s.VIEWS] for r in rows], np.float64
    )
    n = len(rows)
    rng = np.random.Generator(np.random.PCG64(SEED))
    idx = rng.integers(0, n, (10000, n))
    results = {}
    for j, key in enumerate(s.VIEWS):
        answers = [r["answers"][key] for r in rows]
        results[key] = dict(
            mean=float(table[:, j].mean()),
            stops=Counter(a["stop"] for a in answers),
            **{
                k: sum(a[k] for a in answers)
                for k in (
                    "clean",
                    "exact",
                    "blank",
                    "malformed",
                    "feedback",
                    "positions",
                    "prompt",
                )
            },
        )
    diff = {}
    close = results["close"]["positions"]
    for j, key in enumerate(s.VIEWS):
        if key == "close":
            continue
        gain = table[:, s.VIEWS.index("close")] - table[:, j]
        lo, hi = np.quantile(gain[idx].mean(1), [0.025, 0.975])
        budget = results[key]["positions"]
        diff[key] = dict(
            mean=float(gain.mean()),
            limits=[float(lo), float(hi)],
            saved=budget - close,
            saved_fraction=(budget - close) / budget,
            improved=bool(lo > 0),
            pass_both=bool(
                lo > 0 if key == "exchange" else lo > -0.02 and close < budget
            ),
        )
    decision = all(diff[k]["pass_both"] for k in ("default", "grid", "exchange"))
    return dict(
        documents=n,
        domains=Counter(r["genre"] for r in rows),
        views=results,
        paired=diff,
        compositor=decision,
        plus_desk=decision and diff["typeset"]["pass_both"],
    )


def main(pin):
    t = s.begin("result")
    frozen = s.read("sealed", pin)
    b = frozen["bindings"] | s.bind(s.path("sealed"), s.R / "grade.py", metric.CODE)
    rows = list(scores(frozen))
    assert len(rows) == 429
    report = {
        lang: estimate([x for x in rows if x["subset"] == lang])
        for lang in s.DIRECTIONS
    }
    s.publish(
        "result",
        t,
        b,
        sealed=pin,
        ledger=c.rows(SCORES, rows),
        estimates=report,
        seed=SEED,
        draws=10000,
        compositor=all(r["compositor"] for r in report.values()),
        plus_desk=all(r["plus_desk"] for r in report.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
