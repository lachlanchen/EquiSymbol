import pytest
import torch
import torch.nn.functional as F
from radial.stream_script_ink import Ink
from radial.stream_script_projection import Projection, decisions


def test_storage_probability():
    torch.manual_seed(431)
    head = Ink("field").eval()
    aux = Projection(head)
    assert sum(aux.storage().values()) == 912160
    assert 24 * 912160 < 160 * 34840 * 4
    z = F.normalize(torch.randn(7, 160))
    dense = 32 * F.linear(z, head.directions())
    table = aux.project(z)
    torch.testing.assert_close(dense, table, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dense, aux.recover(z), atol=1e-5, rtol=1e-5)
    a = decisions(dense)
    b = decisions(table)
    for p, q in zip(a, b):
        torch.testing.assert_close(p, q)
    with pytest.raises(ValueError):
        aux.project(z.half())
    with pytest.raises(ValueError):
        Projection(head.train())
    with pytest.raises(ValueError):
        Projection(Ink("dense", 128).eval())


def test_bad_deck_and_ties():
    head = Ink("field", 31).eval()
    head.table.data.zero_()
    aux = Projection(head)
    scores, redo = aux.guarded(torch.zeros(2, 160))
    assert redo.all() and scores.isfinite().all()
    first, a, b = decisions(scores)
    assert first.tolist() == [0, 0]
    assert torch.all(a == b) and torch.allclose(a, torch.full_like(a, 1 / 31))
    head.table.data[2, 17] = float("nan")
    with pytest.raises(ValueError):
        Projection(head)


def test_close_gate():
    head = Ink("field", 2).eval()
    p = Projection(head)
    s, use = p.guarded(torch.zeros((1, 160)))
    assert use.tolist() == [True]
    assert decisions(s)[1].item() == 0.5
