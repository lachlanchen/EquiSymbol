from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image

from equisymbol import reading_session as s
from equisymbol.evidence import Scores, Policy


def mark(value, text=None):
    return s.Glyph.from_image(Image.new("L", (4, 6), value), text=text)


def test_local_replacement_has_source_not_annotation():
    a, b, c = mark(20), mark(33), mark(98)
    field = s._Fixed(s.Folio((a, b)), s.Folio((b, c)), ((0, 0, 4, 6), (4, 0, 8, 6)))
    layer = s.Layer(field)
    changed = layer.replace(1, mark(20, text="Z"))
    assert layer.stream(proposed=True).cells == (b, c)
    assert changed.stream(proposed=True).cells == (b, a)
    assert changed.stream().cells == (a, b) and changed.replace(1, None) == layer
    assert changed.replace(1, b).changes == ((1, b),)
    with pytest.raises(ValueError):
        layer.replace(True, c)
    with pytest.raises(ValueError):
        layer.stream(-1, 2)
    with pytest.raises(TypeError):
        layer.replace(0, "a")
    result = Policy("always", None).choose(SimpleNamespace(field=changed), Scores(1, 2, -1, 0, 1))
    assert result.answer.visual.cells == (a,)
    assert result.answer.evidence.cells == (b,)
    assert result.answer.boxes == [[4, 0, 8, 6]]
    assert s._Fixed(s.Folio((a,)), s.Folio((b,))).region(0, 1) is None


def test_recompute_runs_at_edited_sites():
    a, b = mark(10), mark(70)
    q = s.Folio((a, b, a))
    p = np.array([[1.0, 0, 0], [0.0, 0.25, 0], [1.0, 0, 0]], dtype="f4")
    old_mean = torch.arange(24).reshape(3, 8).float()

    def opt(f):
        assert f.cells == (b, a)
        return None, None, None, torch.full((2, 8), 77.0)

    new_mean, features = s._intervene(p, old_mean, q, [(1, b), (2, a)], SimpleNamespace(_question=opt))
    assert torch.equal(new_mean[0], old_mean[0])
    assert new_mean[1:].eq(77.0).all() and old_mean.max() == 23 and p[1, 1] == 0.25
    expected = s.expected(np.array([0, 1, 0]), np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], "f4"))
    np.testing.assert_array_equal(features, expected)
    # The second glyph completes a two-glyph match to the first.
    assert features[:, 10:12].sum() > 0


def test_equal_code_distinct_ink():
    q = s.Folio((mark(10, "z"), mark(11, "z")))
    reader = SimpleNamespace(_question=lambda f: (None, None, None, torch.ones((1, 8))))
    _, actual = s._intervene(np.zeros((2, 1), "f4"), torch.zeros((1, 8)), q, [(0, mark(11))], reader)
    expected = s.expected(np.array([0, 1]), np.asarray([[0], [1]], dtype="f4"))
    np.testing.assert_array_equal(expected, actual)


def test_classify_frame_without_redecoding():
    from radial.stream_folio import png

    f = s.Folio((mark(7), mark(43)))
    assert s._frame_or_image(f.framed()) == f
    gray = png(Image.new("L", (20, 8), 123))
    assert s._frame_or_image(gray) is gray
    photo = png(Image.new("RGB", (20, 8), (248, 190, 56)))
    assert s._frame_or_image(photo).getpixel((0, 0)) == (248, 190, 56, 255)
    with pytest.raises(ValueError):
        s._frame_or_image(b"")


def test_repeated_column_aliases_single_and_missing_sites():
    query = torch.tensor([0, 2, 0, 5, 0, 5, 2, 5, 0])
    keep = torch.tensor([True, True, False, True, False, True, True, True, True])
    unique, k, index = s._classes(query, keep)
    assert torch.equal(unique[index], query) and torch.equal(k[index], keep)
    assert len(unique) == 4 and index[2] != index[0] and index[2] == index[4]
    assert index[3] == index[-2] and index[0] == index[-1]
    probs = torch.tensor([[0.0], [0.15], [0.5], [0.25]])[index].numpy()
    s.expected(query.masked_fill(~keep, -1).numpy(), probs)
