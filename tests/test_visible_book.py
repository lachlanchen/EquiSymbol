import pymupdf as fitz
import pytest
from equisymbol import visible_book as v


def sample():
    with fitz.open() as f:
        for i, text in enumerate(
            [
                "Paper covers village geography and river bends.",
                "",
                "A window of quartz supports the motion sensor.",
            ]
        ):
            p = f.new_page(width=350, height=120)
            if text:
                p.insert_text((20, 30), text, fontsize=13)
            if i != 2:
                p.insert_text((30, 60), "motion sensor", render_mode=3)
        return f.tobytes()


def test_anonymous_index_replay():
    raw = sample()
    model = v.load()
    idx = v.Index.build(raw)
    assert idx.summary()["searched"] == 2
    q = "What supports the motion sensor?"
    one = idx.ask(model, q)
    assert one == idx.ask(model, v.visual.paint(q).strip_labels())
    assert one["bm25"][0]["page"] == 3
    for hits in one.values():
        assert [k["page"] for k in hits] == [3, 1]
        for hit in hits:
            page, taken = idx.locate(raw, hit)
            assert ("motion sensor" in page.text) == (hit["page"] == 3) and taken
    with pytest.raises(ValueError):
        idx.locate(raw + b"\n", one["match"][0])


def test_cover_and_page_ties():
    for n in (0, 1, 638, 640, 641, 1120, 1121, 7900):
        spans = list(v.windows(n))
        assert all(0 < b - a <= 640 for a, b in spans) and len(
            {a for a, b in spans}
        ) == len(spans)
        assert {i for a, b in spans for i in range(a, b)} == set(range(n))
    hits = v.order(
        [(2, 0, 500), (4, 0, 640), (4, 480, 980), (6, 0, 500)], [0.1, 0.8, 0.8, 0.8]
    )
    assert [hit["window"] for hit in hits] == [1, 3, 0]


def test_abstain_when_nothing_searchable():
    with fitz.open() as f:
        f.new_page()
        x = v.Index.build(f.tobytes())
    assert not x.addresses and x.ask(None, "quantity?") == dict(match=[], bm25=[])
