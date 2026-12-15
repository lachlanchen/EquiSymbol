"""Confirm the breadth guard independently of the fitted actors."""

import pytest
from research.glyph_law import retained as r


def table():
    def subset(n):
        return dict(n=n, criterion="exact", sums={a: dict(exact=n) for a in r.ARMS})

    regular = [t + "/" + k for k in r.LANGS for t in ("numbers", "mgsm", "xquad")]
    regular.extend("mlqa/" + k + "/intact" for k in r.LANGS)
    cases = {k: subset(50) for k in regular}
    for layout in r.image.LAYOUTS + (r.image.LOOKUP,):
        cases["books/all/" + layout] = subset(1024)
    for lang in r.LANGS:
        cases[f"transfer/all/{lang}/intact/both"] = subset(360)
    return cases


def test_boundary_and_strata():
    groups = table()
    row = groups["mlqa/en/intact"]["sums"]["shared"]
    row["exact"] = 49
    assert r.gates(groups)["shared"]["passed"]
    row["exact"] = 48
    assert not r.gates(groups)["shared"]["passed"]
    assert r.gates(groups)["dense"]["passed"]
    groups["books/all/compact"]["sums"]["dense"]["exact"] = 1003
    assert not r.gates(groups)["dense"]["passed"]
    groups["transfer/all/zh/intact/both"]["n"] = 359
    with pytest.raises(AssertionError):
        r.gates(groups)


def test_bad_alignment():
    record = ("q", "unit", {"exact": 1})
    sets = {a: {"mlqa/en/intact": [record]} for a in r.ARMS}
    sets["repeat"]["mlqa/en/intact"][0] = ("different", *record[1:])
    with pytest.raises(ValueError):
        r.aggregate(sets)


def test_keeps_both_image_assignments_and_blank():
    sample = dict(exam=[], books=[], transfer=[])
    for mode in ("original", "pictures", "exchange"):
        for blank in (0, 1):
            for side in (0, 1):
                sample["transfer"].append(
                    dict(
                        language="en",
                        track="original",
                        mode=mode,
                        side=side,
                        blank=blank,
                        rank=31,
                        grades={"writer": {"exact": int(blank == 0)}},
                    )
                )
    stats = r.series(sample)
    assert len(stats["transfer/all/en/intact/original"]) == 2
    for state in ("blank", "intact"):
        rows = stats["transfer/all/en/" + state + "/both"]
        assert len(rows) == 4 and {unit for _, unit, _ in rows} == {31}
        assert {a["exact"] for _, _, a in rows} == {int(state == "intact")}
    sample["transfer"].append(sample["transfer"][0])
    with pytest.raises(ValueError):
        r.series(sample)
