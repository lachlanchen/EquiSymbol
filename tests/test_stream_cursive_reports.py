"""Same-picture constraint for independently spelled output."""

import pytest
from test_stream_written_page import glyphs, action
from radial import stream_visible_steps as dec
from research import emit_stream_cursive as raw, read_stream_cursive as reading
from radial import stream_cursive_desk as w
from radial import stream_written_page as p


def test_same_render():
    page = p.Page.query(glyphs())
    e = dec.Emission((action(p.pen.DRAW), action(p.pen.LIFT, 2, 3), action(p.pen.HALT)), "eos")
    a = p.Answer.render(page, e)
    net = w.Writer(w.Cursive().eval().requires_grad_(False))
    other = p.visual.Interpreter(p.visual.Names().eval())
    views = reading.two(a, {"self": net, "teacher": other}, lambda _: None)
    assert views["teacher"]["cells"] == 3
    assert views["self"]["images"] == [g.digest for g in page.cells.cells]
    assert views["self"]["hash"] == a.cells.fingerprint
    assert views["self"]["raw"][1:] == "\ufffc\ufffc"
    assert views["self"]["positions"] == [1, 2]
    assert views["self"]["emissions"] == 1
    for module in net.model.readout.parameters():
        module.fill_(float("nan"))
    with pytest.raises(ArithmeticError):
        reading.two(a, {"self": net, "teacher": other}, lambda _: None)


def test_paths():
    generated = set()
    for arm in w.ARMS:
        assert raw.folder(arm) == w.DOC / arm / "generation"
        for suite in raw.plan.SUITES:
            public, hidden = raw.paths(arm, suite)
            assert public.parent == raw.folder(arm)
            assert hidden.parent == w.LOCAL / arm / "generation"
            assert (public, hidden) != raw.first.paths(suite)
            generated.update((public, hidden, reading.output(arm, suite)))
    assert len(generated) == 2 * 5 * 3
    with pytest.raises(ValueError):
        raw.folder("other")


def test_edited_bit_fails(monkeypatch):
    old = reading.prior.inspect

    def wrong(reply, model, known):
        r = old(reply, model, known)
        if model == 2:
            r["hash"] = "other"
        return r

    monkeypatch.setattr(reading.prior, "inspect", wrong)
    with pytest.raises(ArithmeticError):
        reading.two(None, {"self": 1, "teacher": 2}, None)
