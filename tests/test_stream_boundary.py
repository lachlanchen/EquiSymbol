from contextlib import nullcontext
from types import SimpleNamespace as Obj
import torch
import pytest

from radial import stream_boundary as b
from radial.stream_folio import Folio, Glyph
from radial.stream_spot import Finder, Locator


def blank():
    net = Finder()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    return Locator(net, "ink")


def page(n):
    return Folio(tuple(Glyph(1, 1, bytes([i % 256, 0, 3, 255])) for i in range(n)))


@pytest.mark.parametrize("length", [1, 3, 8, 40, 256])
def test_rank_ties(length):
    m = blank()
    text = page(length)
    spans = b.proposals(m, text)
    assert [(s.begin, s.end) for s, _ in spans] == [
        (i, j + 1) for i in range(length) for j in range(i, min(length, i + 96))
    ][:32]
    assert spans[0][0].receipt() == m.select(text).receipt()
    assert all(v == 0 for _, v in spans)


def test_unique_scores_and_repeated_ink():
    torch.manual_seed(177)
    model = Locator(Finder(), "ink")
    text = page(12)
    a = b.proposals(model, text)
    assert model.select(text).receipt() == a[0][0].receipt()
    assert len(a) == 32 and all(x[1] >= y[1] for x, y in zip(a, a[1:]))


@pytest.mark.parametrize(
    "available,goal,tries",
    [((), None, 32), ((0, 2), 0, 1), ((9, 14), 9, 10), ((31,), 31, 32), ((32,), None, 32)],
)
def test_only_first_available(available, goal, tries, monkeypatch):
    q = Obj(question=None, query=Obj(folio=page(46), verify=lambda: None))
    agent = Obj(guard=nullcontext())
    checked = []

    def attempt(agent, model, q):
        s = model.select(q.query.folio)
        checked.append(s.end)
        return Obj(page=(s.end - 1) if s.end - 1 in available else None, span=s)

    monkeypatch.setattr(b, "consult", attempt)
    raw, picked, log = b.compare(agent, blank(), q)
    assert raw.span.end == 1 and picked.page == goal and log["chosen"] == (goal or 0)
    assert len(checked) == log["tried"] == tries and checked == list(range(1, tries + 1))


def test_wrong_projection_rejected():
    s = b.proposals(blank(), page(4))[0][0]
    with pytest.raises(ValueError):
        b.Fixed(s, "ink").select(page(4).take([3, 2, 1, 0]))
    with pytest.raises(ValueError):
        b.proposals(blank(), page(257))
    with pytest.raises(ValueError):
        b.proposals(blank(), page(0))
