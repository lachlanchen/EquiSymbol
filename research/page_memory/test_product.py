import numpy as np
import pytest
import torch
from research.document_reading.course import Selection
from . import release as rel
from equisymbol import whole_page as w
from equisymbol.phrase_runs import Lexicon
from equisymbol.scan import Field
from radial.stream_folio import Folio, Glyph


def test_coverage_and_blank():
    trie = Lexicon(
        [[], [], [], [], [3], [4], [5], [3, 5]], [0.0, 0.0, 0.0, -15.0, -3.0, -3.0, -3.0, -0.5]
    )
    ids = np.array([0, 3, 4, 5], np.uint16)
    bank = torch.randn(4, 384)
    bank[0].zero_()
    text = Field(np.tile(np.array([1, 2, 2, 3], np.int32), 320), np.zeros((1280, 5), np.int8))
    query = np.array([1, 3, 2], dtype=np.int32)

    def observe(q, erase):
        return w.combine(ids, trie, list(w.plane.fields(q, text, erased=erase)), bank)

    real = observe(query, False)
    assert real.requests.tolist() == [0, 0] and real.count == 1
    assert float(real.coverage.sum()) == 1280
    assert torch.all(real.coverage[:, :3] == 0)
    blank = observe(query, True)
    blank2 = observe(query[::-1].copy(), True)
    for x, y in zip(blank.field, blank2.field, strict=True):
        assert torch.equal(x, y)
    assert not torch.equal(real.field.words, blank.field.words)
    assert not blank.field.optics[:, :3].any()
    assert not blank.field.layout[:, :, 8:].any()
    assert torch.equal(blank.field.sizes, real.field.sizes)
    assert torch.equal(blank.field.optics[:, 3:], real.field.optics[:, 3:])


def test_unknown_preserved():
    original = Glyph(2, 1, bytes([0, 101, 202, 255, 222, 111, 25, 255]))
    tape = Folio((w.plane.atlas()[7], original))
    photo = w.Page(None, "scan", 0.5, w.Sheet.stream(tape))
    old = photo.slice(0, 2)
    assert old.cells[1].rgba == original.rgba
    edited = photo.replace(1, w.plane.atlas()[3])
    assert edited.slice(0, 2, original=True) == old
    assert w.plane.terminal(w.plane.project(old.cells))[-1] == w.plane.UNKNOWN
    assert w.plane.terminal(w.plane.project(edited.slice(0, 2).cells))[-1] == w.plane.NAMES[3]
    assert edited.replace(1, None).slice(0, 2) == old


def test_nonempty_plan():
    plans = [(k, Selection((j,), 1, 32)) for k in range(6) for j in range(4)]
    r = {arm: dict(times=[16.0] * 128) for arm in rel.ARMS}
    assert rel.learn.schedule(r, plans)["epochs"] == 6
    r["local"]["times"] = [100.0] * 128
    assert rel.learn.schedule(r, plans)["epochs"] == 4
    r["local"]["times"] = [800.0] * 128
    assert rel.learn.schedule(r, plans)["epochs"] == 0
    with pytest.raises(ValueError):
        rel.learn.schedule({"page": r["page"]}, plans)
    with pytest.raises(ValueError):
        rel.learn.rate(33, 32)
    assert rel.learn.rate(6, 100) == 0.0003 and rel.learn.rate(100, 100) == pytest.approx(0.00003)


def test_fingerprint(tmp_path):
    file = tmp_path / "reader.json"
    file.write_text('{"format":"unknown"}')
    with pytest.raises(ValueError):
        w.Reader.load(file, "a" * 64)
    with pytest.raises(ValueError):
        w.Reader.load(file, rel.sha(file))
    assert all(rel.Path(k).is_file() for k in rel.CODE)
