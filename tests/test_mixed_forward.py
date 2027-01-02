import numpy as np
import pytest
import torch
from equisymbol.mixed_quotes import answer, choice
from equisymbol.marked_paragraphs import sight
from equisymbol.paired_stream import PairedStrip
from research.mixed_quotes import reopen
from test_open_quote import mark, packet, models, Book, Known, Pen


def field(*ids):
    return PairedStrip.loads(packet([mark(i) for i in ids]))


@torch.inference_mode()
def test_one_prompt():
    pen = Pen(Book(Known()), *models())
    sheet = field(0, 91, 1, 92, 1)
    positions = [1, 3]
    seen = []
    for prompt in (field(1), field(1, 0, 1)):
        response = answer.answer(pen, sheet, prompt, positions)
        plain = pen.read(sheet.eqr, prompt.eqr)
        assert response.writer == plain
        independent = sight.observe(pen.net, [response.request], verify=True)[0]
        np.testing.assert_array_equal(independent.heads, response.products)
        prefix = answer.prefix(pen.net, response.request)
        seen.append(prefix)
        n = prefix.shape[1]
        for intercept in (-1.0, 1.0):
            state = choice.Weight(
                np.zeros(n), np.ones(n), np.r_[np.zeros(n), intercept]
            )
            for k in choice.POLICIES:
                decision = response.decide(state, k, prefix if k == "before" else None)
                got = response.result(sheet, positions, decision)
                if intercept > 0:
                    assert got["packet"] == got["quote"] == field(91).eqr
                    assert (
                        got["interval"] == [1, 2] and got["stop"] == "single_selection"
                    )
                    assert pen.see(got["packet"], prompt.eqr).example.page == (
                        pen.book.first,
                    )
                else:
                    assert got == plain
        assert not any(v.qkv._forward_hooks for v in pen.net.layers)
    assert np.array_equal(*seen)


def test_no_positions():
    pen = Pen(Book(Known()), *models())
    source, q = field(0, 1), field(1)
    obs = answer.answer(pen, source, q, [])
    assert obs.request is None
    assert obs.result(source, [], obs.decide(None)) == pen.read(source.eqr, q.eqr)


def test_cancellation_removes_hooks():
    pen = Pen(Book(Known()), *models())
    req = sight.Request.from_packet(pen.book, field(0, 91), field(1), [1])
    with pytest.raises(ArithmeticError):
        with answer.inspect(pen.net, req):
            assert all(v.qkv._forward_hooks for v in pen.net.layers)
            raise ArithmeticError("interrupted")
    assert not any(v.qkv._forward_hooks for v in pen.net.layers)


def test_replay_inputs():
    assert all(reopen.s.Path(t).is_file() for t in reopen.CODE)
    rng = np.random.default_rng(25)
    state = choice.Weight(
        rng.normal(size=40), np.exp(rng.normal(size=40)), rng.normal(size=41)
    )
    products = rng.normal(size=(3, 12, 40)).astype(np.float32)
    for kind in choice.POLICIES:
        data = products[[2, 2]] if kind == "before" else products[:2]
        d = state.decision(data, kind)
        np.testing.assert_allclose(
            reopen.logits(kind, state, products), d["values"], atol=1e-10
        )
