"""Read the author labels only after 1,536 answers are fixed, retaining every miss."""

from collections import Counter
import sys
import unicodedata

import numpy as np

from research.printed_language import study as pilot
from . import study as s, seal
from .study import c

SEED = 1200721
DRAWS = 10000
ALPHA = 0.05 / 3
LEDGER = s.W / "graded.jsonl.gz"


def normalize(x):
    return unicodedata.normalize("NFC", x or "").strip(" ")


def inputs(pin, *, restore=False):
    receipt = s.read("sealed", pin)
    answers = seal.validate(receipt, restore=restore)
    panel = s.read("panel", receipt["panel"])
    assert panel["turns"] * 4 == len(answers)
    assert set(receipt["arms"]) == set(s.ARMS)
    original = pilot.read("recount", receipt["pilot"])
    assert original["passed"] and original["responses"] == 864
    base = pilot.read("result", original["result"])
    eligibility = {a: base["decision"][a]["passed"] for a in s.ARMS}
    labels = c.read(s.W / "annotations.json", panel["annotations"])
    return receipt, panel, answers, eligibility, labels


def evaluate(answers, panel, labels):
    admitted = [x for x in labels if len(x) == 5]
    assert len(admitted) == panel["articles"]
    pairs = {}
    for row, case in zip(admitted, panel["cases"], strict=True):
        name, q, a, r, b = row
        assert case["id"] == int(name)
        assert case["questions"] == [c.digest(t.encode()) for t in (q, r)]
        pairs[int(name)] = (a, b)
    for row in answers:
        a = row["article"]
        which = row["question"]
        q = which ^ int(row["view"] in ("swap", "type_swap"))
        text = normalize(row["answer"])
        stop = row["stop"] in c.STOP
        assert 1 <= row["steps"] <= 128 and (stop or row["steps"] == 128)
        if row["clear"]:
            assert row["size"] == len(row["answer"])
        done = bool(stop and row["clear"] and row["size"] <= 128)
        yield dict(
            arm=row["arm"],
            case=row["case"],
            article=a,
            view=row["view"],
            question=which,
            clear=row["clear"],
            stopped=stop,
            within=row["size"] <= 128,
            eligible=done,
            exact=done and text == normalize(pairs[a][q]),
            other=done and text == normalize(pairs[a][1 - q]),
            visible=row["visible"],
            seconds=row["seconds"],
        )


def outcome(items, panel):
    g = {(r["article"], r["view"], r["question"]): r for r in items}
    assert len(items) == len(g) == panel["articles"] * 12
    by_view = {}
    names = [r["id"] for r in panel["cases"]]

    def values(a, k):
        return [g[a, k, j] for j in range(2)]

    def both(a, k):
        return all(r["exact"] for r in values(a, k))

    for k in s.VIEWS:
        rows = [r for r in items if r["view"] == k]
        assert len(rows) == 2 * len(names)
        by_view[k] = dict(
            n=len(rows),
            pairs=sum(both(a, k) for a in names),
            model_s=sum(r["seconds"] for r in rows),
            **{
                f: sum(r[f] for r in rows)
                for f in ("exact", "other", "stopped", "within", "clear", "eligible")
            },
        )
    d = {}
    arrays = {}
    for prefix, start, end in (
        ("printed", "intact", "swap"),
        ("typed", "type", "type_swap"),
    ):
        win = []
        unchanged = Counter()
        for a in names:
            win.append(int(both(a, start) and both(a, end)))
            for x, y in zip(values(a, start), values(a, end), strict=True):
                unchanged["identical"] += x["visible"] == y["visible"]
                unchanged["identical_after_hit"] += (
                    x["visible"] == y["visible"] and x["exact"]
                )
                unchanged["changed_correctly"] += x["exact"] and y["exact"]
        d[prefix] = dict(four=sum(win), reports=len(win), **unchanged)
        arrays[prefix] = np.array(win, dtype=np.int8)
    for label, drop in [("non_travel", "travel"), ("not_positional", "position")]:
        ids = [i for i, row in enumerate(panel["cases"]) if not row[drop]]
        d[label] = dict(
            n=len(ids),
            printed=int(arrays["printed"][ids].sum()),
            typed=int(arrays["typed"][ids].sum()),
        )
    return dict(views=by_view, **d), arrays


def interval(one, other, draws):
    diff = one - other
    lo, hi = np.quantile(diff[draws].mean(axis=1), [ALPHA / 2, 1 - ALPHA / 2])
    return dict(
        estimate=float(diff.mean()),
        gain=int((diff > 0).sum()),
        loss=int((diff < 0).sum()),
        lower=float(lo),
        upper=float(hi),
    )


def statistics(panel, rows, pilot_pass):
    reports = panel["articles"]
    idx = np.random.default_rng(SEED).integers(reports, size=(DRAWS, reports))
    totals = {}
    decision = {}
    arms = {}
    for a in s.ARMS:
        totals[a], arms[a] = outcome([r for r in rows if r["arm"] == a], panel)
        totals[a]["printed_minus_typed"] = interval(
            arms[a]["printed"], arms[a]["typed"], idx
        )
        improves = None
        if a != "original":
            d = interval(arms[a]["printed"], arms["original"]["printed"], idx)
            totals[a]["over_original"] = d
            improves = d["lower"] > 0
        v = totals[a]["views"]
        half = 2 * totals[a]["printed"]["four"] >= reports
        erased = (
            max(v[k]["exact"] for k in ("no_article", "no_question")) * 8 <= 2 * reports
        )
        absolute = bool(panel["ready"] and half and erased)
        decision[a] = dict(
            half=half,
            low_erasure=erased,
            absolute=absolute,
            better=improves,
            improved_reliability=absolute and improves,
            prior_pass=pilot_pass[a],
            confirmed_qa=absolute and pilot_pass[a],
        )
    return dict(counts=totals, decision=decision)


def main(pin):
    t = s.begin("result")
    receipt, panel, answers, passed, labels = inputs(pin)
    b = receipt["bindings"] | s.bind(
        s.R / "grade.py", s.path("sealed"), pilot.R / "study.py"
    )
    items = list(evaluate(answers, panel, labels))
    report = statistics(panel, items, passed)
    verification = c.rows(LEDGER, items)
    s.publish(
        "result",
        t,
        b,
        sealed=pin,
        private=verification,
        answers=len(answers),
        articles=panel["articles"],
        seed=SEED,
        draws=DRAWS,
        alpha=ALPHA,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
