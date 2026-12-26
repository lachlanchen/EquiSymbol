"""Score only after both visual logits and written decisions are closed."""

from base64 import b64decode
from collections import Counter, defaultdict
import sys
import numpy as np

from equisymbol.visual_dialogue import reading, reference_action as action
from research.visual_dialogue import common as c
from . import study as s

METHODS = ("both", "book_first", "book_last")
PRIMARY = ("sign", "word")
NONBOOK = ("mgsm", "arc", "ifeval")


def join(data, write):
    labels = c.consume(s.TARGETS, data["targets"])
    decisions = c.consume(s.RAW, write["raw"])
    seen = set()
    for t, d, src in zip(
        labels, decisions, c.consume(s.SOURCES, data["sources"]), strict=True
    ):
        assert t["id"] == d["id"] == src["id"] and d["id"] not in seen
        seen.add(d["id"])
        assert d["photo"] == src["photo"] and d["positions"] > 0
        choice = action.Choice(d["first"], d["second"])
        assert choice.margin == d["margin"]
        ink = b64decode(d["carrier"], validate=True)
        letter = reading.restore({"glyphs.eqg": ink}).spelling()
        assert letter == ("A" if choice.book else "B")
        yield t | dict(
            calls=(letter == "A", *(x > 0 for x in choice.contrasts)),
            ties=(choice.margin == 0, *(x == 0 for x in choice.contrasts)),
        )
    assert len(seen) == data["total"] == write["total"]


def portion(rows):
    eligible = len(rows)
    if not eligible:
        raise ValueError("Empty decision stratum")
    return {
        m: dict(
            n=eligible,
            book=sum(x["calls"][i] for x in rows),
            correct=sum(x["calls"][i] == x["book"] for x in rows),
            ties=sum(x["ties"][i] for x in rows),
        )
        for i, m in enumerate(METHODS)
    }


def families(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["family"]].append(r)
    outcomes = []
    for k in sorted(grouped):
        group = grouped[k]
        if Counter((r["language"], r["book"]) for r in group) != Counter(
            (lang, label) for lang in ("zh", "en") for label in (True, False)
        ):
            raise ValueError("Incomplete family")
        outcomes.append(
            [all(r["calls"][i] == r["book"] for r in group) for i in range(3)]
        )
    n = len(outcomes)
    if n < 16:
        raise ValueError("Too few eligible families")
    a = np.asarray(outcomes, dtype=np.int64)
    draws = np.random.default_rng(1200796).integers(n, size=(10000, n))
    pairs = {}
    for j in (1, 2):
        d = a[:, 0] - a[:, j]
        pairs[METHODS[j]] = dict(
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            delta=float(d.mean()),
            ci=np.quantile(d[draws].mean(1), (0.025, 0.975)).tolist(),
        )
    return dict(
        n=n,
        correct=dict(zip(METHODS, a.sum(0).tolist(), strict=True)),
        comparisons=pairs,
        halves={
            t: portion([r for r in rows if r["book"] == value])
            for t, value in (("book", True), ("ordinary", False))
        },
    )


def report(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["collection"]].append(r)
    assert set(g) == set(PRIMARY + ("order",) + NONBOOK)
    assert all(not r["book"] for k in NONBOOK for r in g[k])
    assert all(r["book"] for r in g["order"])
    complete = {k: families(g[k]) for k in PRIMARY}
    calls = {k: portion(v) for k, v in g.items()}
    order = {
        lang: portion([r for r in g["order"] if r["language"] == lang])
        for lang in ("en", "zh")
    }
    assert all(x["both"]["n"] == 256 for x in order.values())
    absolute = (
        all(4 * r["correct"]["both"] >= 3 * r["n"] for r in complete.values())
        and all(10 * r["both"]["correct"] >= 9 * r["both"]["n"] for r in order.values())
        and all(20 * calls[k]["both"]["book"] <= calls[k]["both"]["n"] for k in NONBOOK)
    )
    improves = all(
        p["ci"][0] > 0 for v in complete.values() for p in v["comparisons"].values()
    )
    return dict(
        primary=complete,
        requests=calls,
        order=order,
        eligible=absolute,
        advantage=improves,
    )


def main(pin):
    tick = s.begin("result")
    written = s.read("write", pin)
    data = s.read("data", written["data"])
    b = written["bindings"] | s.bind(s.path("write"), s.R / "grade.py")
    rows = list(join(data, written))
    assert Counter(x["collection"] for x in rows) == data["counts"]
    s.publish(
        "result",
        tick,
        b,
        write=pin,
        absent=data["absent"],
        total=len(rows),
        **report(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
