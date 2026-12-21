"""Recount answers with integer ratios and draw frequencies instead of gathered predictions."""

from collections import Counter
from decimal import Decimal
from fractions import Fraction
import sys
import numpy as np

from research.ink_prediction import assess as old
from research.visual_dialogue import common as c
from . import assess, study as s


def numeric(x):
    ends = x.endswith("%")
    literal = x[:-1] if ends else x
    if not literal or any(ch not in "0123456789e.-+" for ch in literal) or len(x) > 512:
        return None
    try:
        d = Decimal(literal)
    except ArithmeticError:
        return None
    if not d.is_finite() or abs(d.as_tuple().exponent) > 2048:
        return None
    return Fraction(d) / (100 if ends else 1)


def chart(word, reference):
    if not word:
        return False
    predicted = word.casefold().strip()
    for v in reference:
        v = v.casefold().strip()
        if v == predicted:
            return True
        # The allowed interval for a negative reference reverses order.
        truth = numeric(v)
        p = numeric(predicted)
        if p is not None and truth is not None:
            low, high = sorted([truth * 19, truth * 21])
            if low <= p * 20 <= high:
                return True
    return False


def regrade(receipt):
    raw, source = assess.released(receipt["seal"])
    readings = list(c.consume(assess.LEDGER, receipt["ledger"]))
    assert len(readings) == s.VAL + s.RECHECK
    database = {(x["task"], x["index"]): x for x in readings}
    judge = old.evaluator()
    for task, index, truth in assess.answers(source):
        case = database[task, index]
        inp = source[task][index]
        assert case["family"] == inp["rgb"] and case["clean"] == inp.get("clean", True)
        for k, slot in case["values"].items():
            direct = raw.pop((task, index, k))
            guess = direct["record"]
            text = guess["text"]
            ended = guess["stop"] in ("stop", "close") and bool((text or "").strip())
            assert slot["stop"] == guess["stop"] and slot["usable"] == ended
            assert slot["packet"] == direct["packet"] and slot["feedback"] == len(
                guess["feedback"]
            )
            if task == "chart":
                uncut = chart(text, truth)
                exact = (text or "").strip().casefold() in {
                    a.strip().casefold() for a in truth
                }
                assert (
                    slot["relaxed"] == uncut
                    and slot["exact"] == exact
                    and slot["closed_exact"] == (exact and ended)
                )
            else:
                if text is None:
                    uncut = 0.0
                else:
                    hits = [
                        judge.answer_processor(q) == judge.answer_processor(text)
                        for q in truth
                    ]
                    uncut = sum(min(1, (sum(hits) - i) / 3) for i in hits) / len(hits)
                assert abs(uncut - slot["mmf"]) < 1e-12
            assert abs((uncut if ended else 0.0) - slot["primary"]) < 1e-12
    assert not raw
    return readings


def resample(data, original, draws):
    if original is None:
        assert not data
        return dict(intervals=0, error=0.0)
    pages = sorted({x["family"] for x in data})
    names = sorted(data[0]["values"])
    group = {v: k for k, v in enumerate(pages)}
    assert len(pages) == original["families"] and original["n"] == len(data)
    panel = np.array(
        [[r["values"][k]["primary"] for k in names] for r in data], dtype=float
    )
    families = np.array([group[r["family"]] for r in data])
    # Draw multiplicity for every original image and broadcast to its questions.
    slots = np.random.default_rng(s.SEED).integers(len(pages), size=(draws, len(pages)))
    weights = np.array(
        [np.bincount(row, minlength=len(pages)) for row in slots], dtype=np.int16
    )[:, families]
    dist = weights @ panel / weights.sum(axis=1, keepdims=True)
    diff = []

    def match(r, values, boots):
        diff.append(abs(float(values.mean()) - r["mean"]))
        for j, key in [(0.025, "lower"), (0.975, "upper")]:
            cutoff = (len(boots) - 1) * j
            ordered = np.sort(boots)
            i = int(cutoff)
            estimate = ordered[i] + (cutoff - i) * (ordered[i + 1] - ordered[i])
            diff.append(abs(estimate - r[key]))

    for j, k in enumerate(names):
        r = original["scores"][k]
        assert r["stop"] == Counter(x["values"][k]["stop"] for x in data)
        match(r, panel[:, j], dist[:, j])
    for key, r in original["contrasts"].items():
        a, b = [names.index(k) for k in key.split(" minus ")]
        v = panel[:, a] - panel[:, b]
        assert [int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())] == [
            r["gains"],
            r["losses"],
            r["ties"],
        ]
        match(r, v, dist[:, a] - dist[:, b])
    assert max(diff) < 1e-12
    return dict(intervals=len(diff) // 3, error=max(diff))


def main(result):
    t = s.enter("recount")
    rec = s.read("result", result)
    readings = regrade(rec)
    splits = {
        "all": [x for x in readings if x["task"] == "chart"],
        "restricted": [x for x in readings if x["task"] == "chart" and x["clean"]],
        "scene": [x for x in readings if x["task"] == "scene"],
    }
    assert rec["draws"] == 10000 and rec["seed"] == s.SEED
    checks = {
        k: resample(v, rec["results"][k], rec["draws"]) for k, v in splits.items()
    }
    all_ok = [
        x["lower"] > 0 if i < 3 else x["lower"] >= -0.02
        for i, x in enumerate(rec["decisions"]["tests"])
    ]
    assert len(all_ok) == 6
    assert (rec["decisions"]["chart"], rec["decisions"]["general"]) == (
        all(all_ok[:3]),
        all(all_ok),
    )
    power = rec["power"]
    expected = [
        ("chart", "photograph", "original", "photograph"),
        ("chart", "photograph", "ink", "photograph"),
        ("chart", "photograph", "power", "exchanged"),
        ("chart", "typed", "ink", "typed"),
        ("scene", "photograph", "ink", "photograph"),
        ("scene", "typed", "ink", "typed"),
        ("chart", "photograph", "continued", "photograph"),
        ("chart", "typed", "continued", "typed"),
        ("scene", "photograph", "continued", "photograph"),
        ("scene", "typed", "continued", "typed"),
    ]
    status = []
    for j, (declared, (task, view, arm, control)) in enumerate(
        zip(power["tests"], expected, strict=True)
    ):
        label = f"power.{view} minus {arm}.{control}"
        exact = rec["results"]["all" if task == "chart" else task]["contrasts"][label][
            "lower"
        ]
        assert (declared["task"], declared["comparison"], declared["lower"]) == (
            task,
            label,
            exact,
        )
        status.append(exact > 0 if j in (0, 1, 2, 6) else exact >= -0.02)
        assert status[-1] == declared["passed"]
    assert (power["chart"], power["general"]) == (all(status[:3]), all(status))
    assert sum(len(x["values"]) for x in readings) == 13056
    s.publish(
        "recount",
        t,
        s.bind(s.R / "recount.py", s.R / "assess.py", s.path("result")),
        result=result,
        answers=sum(len(x["values"]) for x in readings),
        bootstrap=checks,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
