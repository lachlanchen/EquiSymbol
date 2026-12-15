import numpy as np
import pytest
from PIL import Image
from radial.ilm.ink import measure, bands, MAX_SPAN, SIZE, key, lift, spans, best_span
from radial.stream_folio import Glyph, Folio
from radial.ilm.language import Input


def test_protected_colour():
    a = Glyph.from_image(Image.new("RGBA", (15, 45), (0, 0, 0, 0)))
    b = Glyph.from_image(Image.new("RGBA", (15, 45), (255, 255, 255, 255)))
    assert not measure(a).any() and not measure(b).any()
    assert a.digest != b.digest
    tape = Input().stream(Folio((a, b)))
    assert lift(tape, 0, 1).visual.cells == (a,)
    assert lift(tape, 1, 1).visual.cells == (b,)
    assert lift(tape, 0, 2).projection.text is None
    assert key((a, b))[:, -2:].tolist() == [[0, 16], [16, 0]]
    c = Glyph.from_image(Image.new("RGB", (8, 4), "black"))
    assert measure(c)[0] == 255
    with pytest.raises(ValueError):
        bands(np.zeros((2, SIZE)), [3, 2])


def test_interval_oracle():
    boxes = [[0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10], [0, 10, 20, 20]]
    table, valid = spans(boxes, [1, 1, 1, 2])
    assert valid.sum() == 7 and table.shape == (4, 32, 4)
    assert best_span((table, valid), (11, 0, 30, 9)) == MAX_SPAN + 1
    assert best_span((table, valid), (0, 10, 19, 20)) == 3 * MAX_SPAN
    assert best_span((table, valid), (0, 25, 22, 35)) == -1
    assert best_span((table, valid), (0, 0, 2, 9)) == -1


def test_alignment_only_with_good_edges():
    from types import SimpleNamespace
    from research.ilm_book_inputs import mapping, supervise

    a = [(0, 2, 6, 10), (6, 2, 13, 10), (13, 2, 20, 10)]
    b = [(0, 2, 13, 10), (13, 2, 20, 10)]
    tracks, sizes = mapping(SimpleNamespace(vertical=False, bands=[(a, b), (a, [])]))
    assert sizes == [(2, 1), (1, 1)]
    assert tracks[0].tolist() == [0, 0, 1, -1, -1, -1] and tracks[1].tolist() == [0, 1]
    raw = dict(phase=np.zeros((3, SIZE)), phase_boxes=a, phase_lines=[0, 0, 0])
    target = supervise(raw, [dict(heading_box=(0, 2, 13, 10), date_box=(13, 2, 20, 10))])
    assert target.tolist() == [[1, 64], [-2, -2]]


def test_negative_exclusions_and_question_identity():
    from research.ilm_book_inputs import queries

    def page(*words):
        return dict(part="dev", entries=[dict(id=w, head=w, next=None) for w in words])

    pages = [page("oak"), page("ash", "elm", "leaf"), page("old")]
    arrays, binds, fingers = queries(Input("trained"), pages, 0, {"ash"})
    assert arrays["query"].shape == (2, 2, 24, SIZE)
    assert arrays["length"].tolist() == [3, 3]
    assert binds[0]["alternative"] == "elm"
    assert all(a != b for a, b in fingers)
    assert not np.any(arrays["query"][:, :, 3:])
    with pytest.raises(ValueError):
        queries(Input("trained"), pages, 0, {"ash", "elm", "leaf", "old"})
