"""Source boundaries and reading at one address are different requirements."""

from types import SimpleNamespace

import numpy as np

from equisymbol.document_eye import index as ix, observe
from research.reading_library import whole, editions, desk, book_result as grade


def test_every_page_and_boundary():
    for name in editions.ALL:
        sample = editions.choose(name, 617)
        assert (
            len(sample) == len(set(sample)) == 8
            and 62 <= min(sample) <= max(sample) <= 555
        )
        assert sample == editions.choose(name, 617)
    cases = [dict(edition=k, page=100 + i) for k in ("A", "B") for i in range(8)]
    assert desk.addresses(7, cases, 101) == dict(chosen=101, specified=107, other=100)
    assert desk.addresses(8, cases, 100) == dict(chosen=100, specified=100, other=101)


def test_reading():
    assert grade.correct(dict(text=" 花　朵。 ", stop="close", valid=True), ["花朵"])
    assert grade.correct(dict(text="Ｍａｒｃｈ", stop="stop", valid=True), ["march"])
    for wrong in ("425", "4:25", "-4.25", "the value was 4.25", ""):
        assert not grade.correct(dict(text=wrong, stop="stop", valid=True), ["4.25"])
    assert not grade.correct(dict(text="one", stop="limit", valid=True), ["one"])
    assert not grade.correct(dict(text="one", stop="stop", valid=False), ["one"])


def test_real_visual_index():
    w = np.zeros(ix.DIM)
    w[0] = 1
    ranker = ix.Ranker(np.zeros(ix.DIM), np.ones(ix.DIM), w)
    eye = SimpleNamespace(
        question=lambda value: SimpleNamespace(
            key="q", view=SimpleNamespace(marks=observe.sharp([9]))
        )
    )
    directory = SimpleNamespace(
        identities=["a", "b", "c"],
        index=ix.Index.build([observe.sharp([k]) for k in (1, 9, 7)]),
        models={tag: ranker for tag in ix.ORDER},
    )
    rows = []
    for i, target in enumerate((1, 2, 3)):
        r = whole.query(directory, eye, "text")
        assert r["selected"] == "b" and r["rank"]["full"] == [2, 1, 3]
        record = grade.rank_grade(
            dict(index=i, kind="question", edition="example", **r), 3, target
        )
        assert record["rank"]["full"] == (2, 1, 3)[i]
        rows.append(
            dict(
                record,
                chosen=dict(valid=True, exact=True),
                specified=dict(valid=True, exact=i < 2),
                other=dict(valid=True, exact=False),
            )
        )
    totals = grade.summarize(rows)
    assert totals["wrong_page_exact"] == 2 and totals["conditional"] == [1, 1]
    assert totals["joint"] == 1 and totals["reading"]["chosen"]["exact"] == 3
