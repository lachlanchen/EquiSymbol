import pytest
from dataclasses import replace
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph
from radial.stream_drawing import Memory, Question, Product, D, strokes, events, resolve


def sample():
    return Folio(tuple(Glyph.from_image(Image.new("L", (15, 14), b)) for b in (0, 35, 77)))


def test_events_addresses():
    assert events([0, 1, 1, 0, 3, 2, 2, 0, 2]) == (1, 3, 2, 2)
    assert resolve((1, 3, 2, 2), (2, 0, 1)) == (2, 0, 1, 0, 2, 2)
    assert resolve((1, 3), (2, 0, 1), (1, 2, 0)) == (2, 0, 1, 2)
    with pytest.raises(ValueError):
        resolve((0,), (2, 0))
    with pytest.raises(ValueError):
        resolve((2,), (1, 2), (1, 1))
    with pytest.raises(ValueError):
        resolve((4,), (1, 2))
    with pytest.raises(ValueError):
        resolve((1,) * 1024, (1, 2))


def test_image_key_permutation_and_absence():
    a = sample()
    ids = (0, 1, 2)
    key = torch.eye(4)[:3]
    s = torch.eye(6)[[0, 4, 0, 3, 2]]
    f = Memory(a, ids, key)
    pred = f.select(s)
    assert pred.indices == (2, 1, 0)
    assert pred.direct_delta < 1e-10 and pred.same_path
    assert pred.visual.fingerprint == a.take(pred.indices).fingerprint
    rev = Memory(a, ids, key.flip(0), order=ids[::-1])
    moved = Memory(a, ids, key.flip(0))
    assert rev.select(s).indices == pred.indices
    assert moved.select(s).indices == (0, 1, 2)
    miss = f.select(torch.eye(6)[[0, 5]])
    assert not miss.visual and miss.indices == ()
    edited = f.select(s, lambda z: f.keys.code(2).repeat(len(z), 1))
    assert edited.indices == (0,) and edited.same_path is None
    hidden = Folio(tuple(replace(g, text="X", suggested="T") for g in a.cells))
    torch.testing.assert_close(strokes(a), strokes(hidden))
    assert Memory(hidden, ids, key).select(s).indices == pred.indices


@pytest.mark.parametrize("style", ["ink", "lookup", "product"])
def test_batch_gradients(style):
    torch.manual_seed(112)
    q = Question(style, 12, 100)
    t = torch.rand(2, 20, 16, 16) if style == "ink" else torch.randint(100, (2, 20))
    both = q(t, torch.tensor([12, 20]))
    single = q(t[:1, :12], torch.tensor([12]))
    torch.testing.assert_close(both[0, :12], single[0])
    both.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in q.parameters())


def test_factor_embedding_rank():
    z = Product(256).double()
    rows = z(torch.arange(256)).reshape(16, 16, D)
    assert all(int(torch.linalg.matrix_rank(plane)) == 1 for plane in rows.movedim(-1, 0))
    assert sum(p.numel() for p in z.parameters()) * 8 == 256 * D
