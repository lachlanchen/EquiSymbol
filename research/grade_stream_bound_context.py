"""Compare a wider joint list against both sealed contextual readers."""

from __future__ import annotations
from collections import Counter, defaultdict
import sys
import numpy as np

from radial.stream_bound_context import BoundedFactors, CAPACITY, COEFFICIENTS
from research.grade_stream_shared_context import verify as earlier, against_previous, old, fit
from research import fit_stream_bound_context as run
from research.stream_context_material import sha, read, write, D, TARGET, paths

RESULT = run.PUBLIC / "result.json"


def authenticated(split, pin):
    source = run.FIT if split == "dev" else run.FREEZE
    if not pin or pin != sha(source):
        raise ValueError("Expected complete archive digest")
    h = read(source)
    weights = read(fit.FIT)["weights"]
    assert h["weights"] == weights and tuple(weights["full"]) == COEFFICIENTS
    assert h["parent"] == (run.PINS[run.FIRST] if split == "dev" else sha(run.FIT))
    assert h["bindings"] == run.binding()
    assert h["source"] == fit.SOURCES[split] and h["archive"] == sha(run.raw(split))
    known = set(read(TARGET / "alphabet.json"))
    panel, original = earlier(split, run.PINS[fit.FIT if split == "dev" else fit.FREEZE])
    assert len(panel) == h["n"]
    rated = []
    checked = defaultdict(list)
    worst = 0.0
    for i, ((x, j), prev, r) in enumerate(
        zip(panel, original, old.read_rows(run.raw(split)), strict=True)
    ):
        assert i == r["ordinal"] and j == r["donor"]
        result = {}
        for key, raw in old.exchanges(x, panel[j][0]).items():
            obs = r[key]
            assert obs["wire"] == raw.fingerprint
            f = BoundedFactors(**obs["factors"])
            initial = prev[key][0]
            assert set(f.chars) <= known and len(set(f.chars)) == len(f.chars) == CAPACITY
            assert f.chars[: len(initial.chars)] == initial.chars and f.next_char == initial.next_char
            scores = np.asarray([f.vision, f.given_left, f.given_right])
            assert (
                scores.shape == (3, CAPACITY) and np.isfinite(scores).all() and (scores[1:] <= 0).all()
            )
            parent = np.asarray([initial.vision, initial.given_left, initial.given_right])
            worst = max(worst, float(np.abs(parent - scores[:, : len(initial.chars)]).max()))
            assert worst < 0.0002
            certificate = f.certificate()
            assert certificate == obs["check"]
            s = scores[0] + COEFFICIENTS[0] * scores[1] + COEFFICIENTS[1] * scores[2]
            assert certificate["best"] == s.max() and certificate["strict"] == bool(s.max() > f.outside)
            pred = {k: old.prediction(f, w) for k, w in weights.items()}
            choices = {k: v[0] for k, v in pred.items()}
            assert old.arms(f, weights) == choices == obs["decisions"]
            result[key] = f, choices, pred
            checked[key].append(certificate["strict"])
        rated.append(result)
    return panel, rated, original, checked, worst


def summarize(split, group):
    panel, full, initial, flags, drift = group
    p, _, key = paths(split)
    assert sha(key) == read(p)["references"]
    rows = old.scores(split, key, panel, full)
    before = old.scores(split, key, panel, initial)
    counts = old.table(rows)
    counts["initial"] = old.table(before)
    counts["gain_over_shortlist"] = against_previous(rows, before)
    counts["types"] = len(Counter(z["letter"] for z in rows))
    counts["contrasts"] = old.pairs(rows)
    counts["worst_term_difference"] = drift
    counts["groups"] = {
        k: {v: old.table([z for z in rows if z[k] == v]) for v in sorted({z[k] for z in rows})}
        for k in ("book", "pieces")
    }
    counts["certified"] = {k: sum(v) for k, v in flags.items()}
    counts["on_original"] = {
        str(t): old.table(part)
        for t in [False, True]
        if (part := [r for r, c in zip(rows, flags["original"], strict=True) if c == t])
    }
    return rows, counts


def main(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not __debug__:
        raise ValueError("Checks required")
    primary = authenticated("test", pin)
    dev = authenticated("dev", sha(run.FIT))
    inputs, prior = old.verify_blind("test", old.SEALED, D / "test-scores.jsonl.gz")
    assert all(x == y for x, y in zip(inputs, primary[0], strict=True))
    rows, result = summarize("test", primary)
    result["development"] = summarize("dev", dev)[1]
    old_rows = old.scores("test", paths("test")[2], inputs, prior)
    assert old.table(old_rows)["correct"] == read(old.P / "test-result.json")["correct"]
    assert result["initial"]["correct"] == read(fit.PUBLIC / "result.json")["correct"]
    result["to_prior"] = change = against_previous(rows, old_rows)
    result["qualified"] = (
        len(rows) == 636
        and result["correct"]["full"] >= 0.90 * len(rows)
        and all(result["contrasts"][k]["interval"][0] > 0 for k in old.CONTROLS)
        and result["gain_over_shortlist"]["interval"][0] > 0
        and change["interval"][0] > -0.02
    )
    result["freeze"] = pin
    result["sources"] = {
        p: sha(p)
        for p in (
            "research/grade_stream_bound_context.py",
            "research/grade_stream_shared_context.py",
            "research/grade_stream_context.py",
        )
    }
    write(RESULT, result)
    print("verified", sha(RESULT), result["qualified"], result["correct"], change, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
