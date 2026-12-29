import itertools
import numpy as np
from rapidfuzz.distance.Levenshtein import distance
from research.reading_reflow import estimates as e, check, pictures as p, grade as g
from research.reading_windows import outcomes


def test_myers_over_empty_unicode_and_long():
    words = [
        "".join(x)
        for n in range(5)
        for x in itertools.product(("a", "𠮷", " "), repeat=n)
    ]
    words += [("a𠮷 " * 400)[: 127 + i] for i in (0, 1, 2, 800)]
    for u in words:
        for v in words:
            assert check.distance(u, v) == distance(u, v)


def test_print_and_geometric_pause():
    original = p.printing.Print("en")
    extra = p.Other("en")
    text = "Which passages hold up after a change of paper? " * 12
    views = p.sheets(original, extra, text)
    gaps = {k: g.gaps(text, v[2]) for k, v in views.items()}
    assert all(h for h in gaps.values())
    edge = gaps["serif"][0][0]
    sample = np.zeros((3, 6), dtype=int)
    sample[:, 1] = int(edge) - 9
    sample[:, 3] = int(edge) + 4
    sample[2, 1:4:2] += 35
    sample[1, 5] = 1
    assert g.matched(sample, gaps["serif"])[0:2] == (1, 0)
    assert g.matched(sample, [(edge, False)])[0:2] == (0, 1)
    assert views["serif"][1][0] == 802
    assert len(gaps["serif"]) > len(gaps["clean"])


def test_bootstrap_regrouping_with_a_failure_and_a_cap():
    rows = []
    multi = {}
    for i in range(8):
        k = str(i)
        multi[k] = {}
        for absent in (False, True):
            laws = {}
            for m, arm in enumerate(check.w.METHODS):
                v = dict(
                    failure="bad" if m + i == 5 else None,
                    released=not absent or i % 3 == 1,
                    elapsed=0.2 * (1 + i),
                    spelling="a",
                    left=0,
                    right=1,
                    view="typed",
                )
                if arm == "general" and not v["failure"]:
                    v["record"] = dict(
                        stop="cap" if i == 2 else "eos",
                        valid=True,
                        text="?" if absent else "a",
                    )
                hit = outcomes.result(arm, v, "abc", [] if absent else [[0, 1]], None)
                if arm in e.s.ARMS:
                    hit["visual"] = dict(
                        marks=3,
                        visible=2,
                        holes=0,
                        read=3,
                        edits=i % 3,
                        ink_edits=0,
                        inserted=0,
                        good_gaps=0,
                        bad_gaps=0,
                        missed_gaps=0,
                    )
                laws[arm] = hit
            multi[k][absent] = laws
            rows.append(dict(absent=absent, group=k, laws=laws))
    rep = e.study(rows[::-1])
    errors = []
    check.recalc(multi, rep, errors)
    assert max(errors) < 1.0e-11
    assert rep["methods"]["general"]["totals"]["caps"] == 2
