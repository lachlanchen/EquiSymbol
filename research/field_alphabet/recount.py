"""Use direct six-column arrays and a second interpretation of all visible events."""

from collections import Counter
import sys
import numpy as np
from research.page_alphabet.recount import exact
from research.visual_dialogue import common as c
from research.inline_glyphs import choose
from . import study as s, grade


def count(rows, stats):
    assert len(rows) == 64
    boot = np.random.default_rng(1261229).integers(64, size=(10000, 64))

    def interval(y):
        return np.percentile(y.sum(1)[boot].sum(1) / 128, [2.5, 97.5]).tolist()

    raw = {}
    for method, value in stats["arms"].items():
        scores = [[q["methods"][method]["score"] for q in f["turns"]] for f in rows]
        right = np.array([[int(q["whole"]) for q in row] for row in scores])
        y = right[:, :2] * right[:, 2:4]
        assert y.sum() == value["paired"] and y.prod(1).sum() == value["four"]
        assert value["pairs"] == 128 and value["rate"] == y.sum() / 128
        assert interval(y) == value["interval"]

        def counts(col):
            x = [turns[i] for turns in scores for i in col]
            cols = [f for f in x[0] if f != "failure"]
            return dict(
                n=len(x),
                outcomes=dict(Counter(a["failure"] for a in x)),
                **{f: sum(a[f] for a in x) for f in cols},
            )

        assert counts((0, 1, 2, 3)) == value["mixed"]
        assert (
            counts((4,)) == value["type_only"] and counts((5,)) == value["picture_only"]
        )
        for j, lang in enumerate(("en", "zh")):
            assert counts((j, j + 2)) == value["language"][lang]["mixed"]
            assert y[:, j].sum() == value["language"][lang]["paired"]
        raw[method] = y
    for key, rec in stats["contrasts"].items():
        u, v = key.split("_minus_")
        y = raw[u] - raw[v]
        assert rec == dict(
            mean=y.sum() / 128,
            gains=(y > 0).sum(),
            losses=(y < 0).sum(),
            interval=interval(y),
        )
    return {k: int(y.sum()) for k, y in raw.items()}


def main(pin):
    start = s.begin("recount")
    report = s.read("result", pin)
    rows, archives, controls, refs = grade.sources(report["sealed"])
    grades = list(c.consume(s.W / "grades.jsonl.gz", report["grades"]))
    reads = 0
    for row, new, old, r, truth in zip(
        rows, archives, controls, grades, refs, strict=True
    ):
        assert (
            choose.project(truth) == row
            and r["rank"] == row["rank"]
            and r["pool"] == row["pool"]
        )
        for q, x, y, t in zip(
            truth["questions"], new["turns"], old["turns"], r["turns"], strict=True
        ):
            assert (q["zh"], q["variant"], q["question"]) == (
                t["zh"],
                t["variant"],
                t["question"],
            )
            for key, judgment in t["methods"].items():
                if key in ("page", "page_given"):
                    claim = y["methods"]["page"][
                        "actual" if key == "page" else "supplied"
                    ]
                else:
                    claim = x["claims"][key]
                assert judgment["score"] == exact(row, q["pieces"], claim)
                reads += 1
    assert reads == 6144
    sign, word = [report["by_domain"][k] for k in ("sign", "word")]
    counts = {
        k: count([r for r in grades if r["pool"] == k], x)
        for k, x in report["by_domain"].items()
    }
    passes = (
        min(x["contrasts"]["ink_minus_page"]["interval"][0] for x in (sign, word)) > 0
    )
    floors = all(
        counts[k]["ink"] >= 64
        and min(x["arms"]["ink"][t]["whole"] for t in ("type_only", "picture_only"))
        >= 32
        for k, x in report["by_domain"].items()
    )
    physical = (
        min(x["contrasts"]["ink_minus_fixed"]["interval"][0] for x in (sign, word)) > 0
    )
    head = (
        sign["contrasts"]["ink_minus_ordinary"]["interval"][0] > 0
        and counts["word"]["ink"] + 6 >= counts["word"]["ordinary"]
    )
    assert report["decision"] == dict(
        improved=passes,
        floors=floors,
        eligible=passes and floors,
        physical=physical,
        verified_heading=head,
    )
    s.publish(
        "recount",
        start,
        report["bindings"]
        | s.bind(s.path("result"), s.FULL / "recount.py", s.R / "recount.py"),
        result=pin,
        logical=reads,
        passed=True,
        paired=counts,
        decision=report["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
