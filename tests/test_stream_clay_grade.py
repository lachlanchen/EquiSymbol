"""A display stream may be empty even when other tablets have signs."""

from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image
import numpy as np
import pytest

from radial.stream_clay_context import K, Eye, Lexicon
from radial.stream_folio import Glyph
from research.emit_stream_clay_order import (
    MODES,
    Record,
    observed,
    one_hot,
    save,
    load_record,
    nearest,
    unit,
)


@pytest.mark.parametrize("cut", (0.1, 0.98))
def test_private_clay_packet(cut):
    img = Image.new("RGB", (210, 91), (84, 42, 23))
    items = [dict(box=(x, 7, x + 30, 43), score=0.9) for x in [118, 13, 68, 165]]
    stream, gate, positions = observed(img, dict(rects=items), cut)
    assert gate == (cut < 0.9)
    assert positions.tolist() == ([1, 2, 0, 3] if gate else [])
    gallery = {k: Glyph.from_image(Image.new("RGB", (12, 15), (k, 55, 44))) for k in (45, 79)}
    study = SimpleNamespace(model=Lexicon(Eye(), np.zeros((K, K)), 1, 0.5, gallery), training=gallery)
    labels = np.asarray([45, 45, 79, 45], np.int64)[: len(stream)]
    laws = {k: one_hot(labels) for k in MODES}
    rec = Record("test", stream, gate, positions, laws, None)
    buf = BytesIO()
    with ZipFile(buf, "w") as f:
        frames = save(f, 0, rec, study)
        assert bool(frames) == gate
    with ZipFile(buf) as f:
        out = load_record(f, 0, "test", stream, gate, positions, study)
        for k in laws:
            assert np.array_equal(laws[k], out.laws[k])
        if gate:
            with pytest.raises(AssertionError):
                load_record(f, 0, "test", stream, gate, positions[::-1], study)


def test_stable_nearest_control():
    v = np.array([[1, 1], [2, 2], [3, 0], [-1, 0]], float)
    labels = np.array([23, 9, 8, 6])
    assert nearest(v, unit(v), labels).tolist() == [23, 23, 8, 6]
    assert not len(nearest(v[:0], unit(v), labels))


def test_assignment_precedes_grades_and_absent_is_a_miss():
    from research.grade_stream_clay_order import matches, measure, summarize, decision

    im = Image.new("RGB", (220, 50))

    def cells(x):
        return (x, 5, x + 25, 40)

    raw = dict(rects=[dict(box=cells(i), score=0.8) for i in (163, 70, 12, 113)])
    folio, yes, idx = observed(im, raw, 0.25)
    assert idx.tolist() == [2, 1, 3, 0]
    target = dict(
        boxes=[dict(box=cells(i), label=c + 1) for i, c in ((70, 7), (12, 8), (113, 40), (46, 7))],
        views={"ink": [0, 0, 150, 50]},
    )
    votes = np.zeros(K, np.int64)
    votes[7], votes[8] = 3, 100

    def law(method):
        z = one_hot([8, 7 if method == "context" else 8, 8, 7])
        return z * 0.9 + (votes > 0) * 0.05 if method not in ("nearest", "frequent") else z

    row = Record("x", folio, yes, idx, {k: law(k) for k in MODES}, None)
    m = matches(row, target)
    res = measure(row, m, votes)
    total = summarize([res, res])
    assert total["all"]["detected"] == 8 and total["all"]["matched"] == 6
    assert total["all"]["supported"] == 4 and total["admitted"]["targets"] == 8
    assert total["all"]["by_frequency"]["absent"] == {"targets": 2, "matched": 2}
    s = total["all"]["methods"]["context"]
    assert s["exact"] == 4 and s["recall"] == 0.5 and s["given_match"] == 2 / 3 and s["conditional"] == 1
    diff = total["differences"]
    assert diff["context-eye"]["ci"] == [0.25, 0.25]
    assert decision(diff)["proposed"] == "context"
    diff["context-eye"]["ci"][0] = 0
    assert decision(diff)["proposed"] is None
