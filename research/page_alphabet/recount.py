"""Second path from the physical replies. Reassemble both requested orders."""

from collections import Counter
import sys
import numpy as np
from research.inline_glyphs import choose
from research.visual_dialogue import common as c
from . import study as s, seal


def exact(page, pieces, claim):
    want = [
        (int(k["picture"]), k["mark"] if k["picture"] else k["text"]) for k in pieces
    ]
    present = claim is not None
    got = claim["answer"]["record"] if present else {}
    seen = [
        (1, k["mark"]) if "mark" in k else (0, k["text"]) for k in got.get("parts", [])
    ]
    matching = (
        present
        and claim["input"]["rgb"] == page["image"]
        and claim["input"]["slots"] == page["rows"]
    )
    ended = got.get("stop") in ("stop", "close")
    valid = ended and all(z is not None for _, z in seen)
    medium = valid and [a for a, b in want] == [a for a, b in seen]

    def channel(j):
        return valid and [v for a, v in want if a == j] == [
            v for a, v in seen if a == j
        ]

    ordered = valid and seen == want
    reordered = valid and not ordered and Counter(seen) == Counter(want)
    checks = [
        ("no_page", present),
        ("wrong_page", matching),
        ("capped", ended),
        ("invalid_bytes", valid),
        ("wrong_channels", medium),
        ("wrong_order", not reordered),
        ("different", ordered),
    ]
    reason = next((name for name, ok in checks if not ok), "success")
    return dict(
        opened=present,
        read_page=matching,
        ended=ended,
        valid=valid,
        typed=channel(0),
        pictured=channel(1),
        channels=medium,
        ordered=ordered,
        reordered=reordered,
        whole=reason == "success",
        failure=reason,
    )


def check(rows, report):
    boot = np.random.default_rng(1200362).integers(64, size=(10000, 64))
    arrays = {}
    for k, split in report["by_domain"].items():
        chosen = [r for r in rows if r["pool"] == k]
        assert len(chosen) == 64
        for view, values in split.items():

            def bounds(arr):
                return np.percentile(
                    arr.sum(1)[boot].sum(1) / 128, [2.5, 97.5]
                ).tolist()

            for mode in (
                ("index", "page", "shift") if view == "supplied" else ("index", "page")
            ):
                r = values[mode]
                outcomes = [
                    [q["methods"][mode][view] for q in ex["turns"]] for ex in chosen
                ]
                whole = np.array(
                    [[int(a["whole"]) for a in answers] for answers in outcomes]
                )
                pairs = whole[:, :2] * whole[:, 2:4]
                arrays[k, view, mode] = pairs
                assert r["interval"] == bounds(pairs)
                assert (
                    r["rate"] == pairs.sum() / 128
                    and r["paired"] == pairs.sum()
                    and r["pairs"] == 128
                )
                assert r["four"] == pairs.prod(1).sum()

                def counts(col):
                    x = [turns[i] for turns in outcomes for i in col]
                    cols = [f for f in x[0] if f != "failure"]
                    return {
                        "n": len(x),
                        "outcomes": dict(Counter(a["failure"] for a in x)),
                        **{f: sum(a[f] for a in x) for f in cols},
                    }

                assert counts((0, 1, 2, 3)) == r["mixed"]
                assert (
                    counts((4,)) == r["type_only"] and counts((5,)) == r["picture_only"]
                )
                for j, lang in enumerate(("en", "zh")):
                    assert counts((j, j + 2)) == r["language"][lang]["mixed"]
                    assert r["language"][lang]["paired"] == pairs[:, j].sum()
            for key in ("index", "shift") if view == "supplied" else ("index",):
                diff = arrays[k, view, "page"] - arrays[k, view, key]
                assert values["page_minus_" + key] == dict(
                    mean=diff.sum() / 128,
                    gains=(diff == 1).sum(),
                    losses=(diff == -1).sum(),
                    interval=bounds(diff),
                )
    ok = {}
    for k in ("index", "page"):
        actual = [x["actual"] for x in report["by_domain"].values()]
        primary = min(x[k]["paired"] for x in actual) >= 64
        controls = all(
            x[k][a]["whole"]
            >= max(32, x["page" if k == "index" else "index"][a]["whole"] - 3)
            for x in actual
            for a in ("type_only", "picture_only")
        )
        ok[k] = dict(primary=primary, controls=controls, eligible=primary and controls)
    assert ok == report["eligible"]
    assert report["improvement"] == all(
        v["actual"]["page_minus_index"]["interval"][0] > 0
        for v in report["by_domain"].values()
    )
    return {"/".join(key): int(x.sum()) for key, x in arrays.items()}


def main(pin):
    start = s.begin("recount")
    report = s.read("result", pin)
    sources, actual = seal.reopen(report["sealed"])
    history = c.read(choose.SOURCE, s.REQUESTS)
    refs = c.consume(choose.DATA / "answers.jsonl.gz", history["files"]["answers"])
    grades = list(c.consume(s.W / "grades.jsonl.gz", report["grades"]))
    n = 0
    for src, out, truth, r in zip(sources, actual, refs, grades, strict=True):
        assert (
            src == choose.project(truth)
            and r["rank"] == src["rank"]
            and r["pool"] == src["pool"]
        )
        for a, b, g in zip(out["turns"], truth["questions"], r["turns"], strict=True):
            assert (g["variant"], g["zh"], g["question"]) == (
                b["variant"],
                b["zh"],
                a["question"],
            )
            for method, calls in a["methods"].items():
                for v, x in calls.items():
                    assert exact(src, b["pieces"], x) == g["methods"][method][v]
                    n += 1
    assert n == 3840
    pairs = check(grades, report)
    s.publish(
        "recount",
        start,
        report["bindings"] | s.bind(s.R / "recount.py", s.path("result")),
        result=pin,
        cases=len(sources),
        logical=n,
        intervals=16,
        pairs=pairs,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
