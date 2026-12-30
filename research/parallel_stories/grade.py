"""Join movie-specific answer aliases once the two complete renderings are sealed."""

from collections import Counter
import sys
import numpy as np

from research.continuing_ink.grade import normal
from . import emit as e, study as s
from .study import c

SEED = 30270145
DRAWS = 10000
SCORES = "scores.jsonl.gz"


def answer(raw, arm):
    if "artifacts" not in raw:
        return None, "unavailable"
    doc = raw["artifacts"]["record"]
    data = doc["answer"] if arm == "author" else doc["controls"][arm]
    return (data["proposed"] or {}).get("text"), data["stop"]


def grade(raw, arm, refs):
    text, stop = answer(raw, arm)
    stopped = stop == ("complete" if arm == "root" else "eos")
    valid = bool(stopped and text and text.strip())
    terms = normal(text) if valid else ()
    labels = [normal(ref) for ref in refs]

    def f1(ref):
        return (
            2 * sum((Counter(terms) & Counter(ref)).values()) / (len(terms) + len(ref))
            if terms
            else 0.0
        )

    return dict(
        valid=int(valid),
        stopped=int(stopped),
        exact=int(valid and terms in labels),
        literal=int(valid and text in refs),
        f1=max(map(f1, labels)),
    )


def join(guard):
    d = s.read("reserve", guard["reserve"], gold=True)
    observed = s.read("read", guard["read"])
    assert guard["verified"] and observed["reserve"] == guard["reserve"]
    responses = iter(c.consume(s.W / e.ROWS, observed["files"][e.ROWS]))
    for entry, target in zip(
        d["roster"], c.consume(s.W / s.GOLD, d["files"][s.GOLD]), strict=True
    ):
        assert all(entry[k] == target[k] for k in ("movie", "id"))
        primary = {}
        for k in e.MODES:
            row = next(responses)
            assert k == row["kind"] and row["id"] == entry["id"]
            answers = target["first" if k == "first" else "second"]["answers"]
            assert answers and all(answers)
            for arm in e.NAMES:
                primary[k + "_" + arm] = grade(row, arm, answers)
        overlap = any(
            normal(a) == normal(b)
            for a in target["first"]["answers"]
            for b in target["second"]["answers"]
        )
        yield dict(
            id=entry["id"], movie=entry["movie"], scores=primary, compatible=overlap
        )
    assert next(responses, None) is None


def summarize(rows):
    ids = list(dict.fromkeys(r["movie"] for r in rows))
    n = len(rows)
    films = len(ids)
    assert 24 <= films <= 64 and films <= n <= 2 * films
    counts = Counter(r["movie"] for r in rows)
    assert set(counts.values()) <= {1, 2}
    x = np.random.Generator(np.random.PCG64(SEED)).integers(0, films, (DRAWS, films))
    denom = np.array([counts[k] for k in ids])[x].sum(1)

    def contrast(left, right):
        values = Counter()
        gains = losses = 0
        for r in rows:
            a, b = r["scores"][left], r["scores"][right]
            gains += a["exact"] > b["exact"]
            losses += a["exact"] < b["exact"]
            values[r["movie"]] += a["f1"] - b["f1"]
        delta = np.array([values[k] for k in ids])[x].sum(1) / denom
        return dict(
            mean=sum(values.values()) / n,
            limits=np.quantile(delta, [0.025, 0.975]).tolist(),
            exact_gains=gains,
            exact_losses=losses,
            film_macro=sum(values[k] / counts[k] for k in ids) / films,
        )

    paired = {}
    summary = {}
    for view in ("first", "second", "displaced"):
        for arm in e.NAMES:
            key = view + "_" + arm
            series = [r["scores"][key] for r in rows]
            summary[key] = {
                k: sum(s[k] for s in series)
                for k in ("exact", "literal", "valid", "stopped")
            }
            summary[key]["f1"] = sum(s["f1"] for s in series) / n
        if view != "displaced":
            for other in ("root", "continue"):
                paired[view + "-" + other] = contrast(
                    view + "_author", view + "_" + other
                )
    paired["second-displaced"] = contrast("second_author", "displaced_author")
    both = {
        arm: {
            k: sum(
                r["scores"]["first_" + arm][k] * r["scores"]["second_" + arm][k]
                for r in rows
            )
            for k in ("exact", "valid", "literal")
        }
        for arm in e.NAMES
    }
    gates = dict(
        sufficient=films >= 24, paired=all(x["limits"][0] > 0 for x in paired.values())
    )
    for view in ("first", "second"):
        metrics = summary[view + "_author"]
        gates[view + "_readable"] = metrics["valid"] * 100 >= 95 * n
        gates[view + "_threshold"] = metrics["f1"] >= 0.5
    return dict(
        questions=n,
        films=films,
        matching_aliases=sum(r["compatible"] for r in rows),
        methods=summary,
        paired=paired,
        both=both,
        gates=gates,
        qualifies=all(gates.values()),
        seed=SEED,
        draws=DRAWS,
    )


def main(pin):
    start = s.start(
        "result",
        s.path("seal"),
        s.path("read"),
        s.path("reserve"),
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        "research/continuing_ink/grade.py",
    )
    guard = s.read("seal", pin)
    rows = list(join(guard))
    result = summarize(rows)
    print(result["questions"], result["both"], result["gates"], flush=True)
    s.finish(
        "result",
        start,
        seal=pin,
        mode=guard["mode"],
        files={SCORES: c.rows(s.W / SCORES, rows)},
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
