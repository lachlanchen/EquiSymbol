"""Interval, controller and shared-weight invariants for expanded glyph writing."""

from types import SimpleNamespace
import pytest
import torch

from equisymbol.answer_runs.law import Page
from equisymbol.full_script import alphabet as a
from equisymbol.full_script.model import Extension
from equisymbol.phrase_ink.model import Reader
from equisymbol.following_ink.model import Shape


def seed():
    return SimpleNamespace(
        paths=((), (2,), (3,), (2, 3)),
        count=4,
        seeds=((99,), (10,), (11,), (12,), (13,), (14,)),
        width=6,
        prefix=(5, 3),
        suffix=(4, 0),
        lookup=(2, 4, 4, 3),
    )


def test_paths_and_controls():
    base = seed()
    q = a.add(base, [((4,), (16, 17)), ((3, 4), (18,))])
    assert q.paths[:4] == base.paths and q.prefix == (7, 3)
    assert q.suffix == (6, 0) and q.lookup == (2, 6, 6, 3)
    assert [q.seeds[i] for i in q.lookup] == [base.seeds[i] for i in base.lookup]
    assert q.seeds[4] == (16, 17) and q.seeds[5] == (18,)
    with pytest.raises(ValueError):
        a.add(base, [((2, 3), (49,))])
    with pytest.raises(ValueError):
        a.add(base, [])


def test_keeping_all_addresses():
    q = a.add(seed(), [((4,), (16, 17)), ((3, 4), (18,))])
    page = (2, 3, 4, 4, 2, 3, 4, 1, 2, 3, 1)
    m = Page(q.paths, q.indices, page, barrier=1)
    assert a.confirm((2, 3, 1, 1, 2, 3, 1, 1, 2, 3, 1), page, 4)
    for group in ((1, 2, 4), (1, 5), (3, 4)):
        c = m.cursor()
        for v in group:
            assert v in c.options()
            c.advance(v)
        assert c.intervals() == [(0, 3), (4, 7)]
        assert set(c.options()) == {0, 4}
        c.advance(4)
        assert c.intervals() == [(0, 4)]


def test_literal_decoder():
    assert a.ordinary("Ġa") == " a"
    assert a.ordinary("æ¼¢") == "漢"
    with pytest.raises(UnicodeDecodeError):
        a.ordinary("æ¼")


def test_shared_rows_and_shifts():
    body = Reader(
        Shape(
            6,
            width=16,
            hidden=24,
            layers=2,
            heads=2,
            kv=1,
            head=8,
            choices=4,
            max_steps=128,
        )
    )
    torch.manual_seed(171)
    with torch.no_grad():
        for p in body.parameters():
            p.uniform_(-0.25, 0.25)
    plus = torch.randn(3, 16)
    joint = Extension(body, plus)
    assert (
        joint.layers is body.layers
        and joint.shape.rows == 9
        and joint.output is body.output
    )
    flat = torch.cat((body.embedding.weight[:4], plus, body.embedding.weight[4:]))
    ids = torch.arange(9)
    assert torch.equal(flat, joint.embedding(ids))
    sample = torch.randn(8, 16)
    assert torch.equal(joint.head(sample)[:, :4], body.head(sample))
    torch.testing.assert_close(joint.head(sample), sample @ flat[:7].T)
    with torch.inference_mode():
        x, _ = body.hidden(torch.tensor([[0, 1, 4, 5, 3]]))
        z, _ = joint.hidden(torch.tensor([[0, 1, 7, 8, 3]]))
        assert torch.equal(x, z)
    with pytest.raises(ValueError):
        Extension(body, plus[:0])
    with pytest.raises(IndexError):
        joint.embedding(torch.tensor([9]))
