"""Boundaries of the published groups in both languages."""

import pytest
from research.service_rows import capture


def test_no_single_tail():
    for total in range(1, 35):
        a = list(range(total))
        batches = list(capture.groups(a))
        assert sum(batches, []) == a and all(len(b) == 4 for b in batches[:-1])
        assert 1 <= len(batches[-1]) <= 5 and (total == 1 or len(batches[-1]) != 1)
    assert [len(t) for t in capture.groups(range(9))] == [4, 5]


@pytest.mark.parametrize("lang", ["en", "tc"])
def test_keep_region_break(lang):
    def header(k):
        return dict(
            no=k,
            cells=[
                dict(text=x, visible=True, type="TH")
                for x in ("R", *capture.LABELS[lang])
            ],
        )

    def body(k):
        return dict(
            no=k,
            cells=[
                dict(text=x, visible=True, type="TD") for x in ("X", "Y", "0000 0000")
            ],
        )

    rows = [dict(cells=[{}]), header(1), body(2), body(3), header(4), body(5)]
    assert [(i, len(r)) for i, r in capture.blocks(rows, lang)] == [(1, 2), (4, 1)]
    rows[2]["cells"][1]["visible"] = False
    with pytest.raises(AssertionError):
        capture.blocks(rows, lang)
