"""Physical decisions and unpadded decoding on the real architecture with random weights."""

import pytest
import torch
from radial.stream_visible_law import Edge
from equisymbol.visual_dialogue import flow as f, surface as u

pytest_plugins = ["test_visual_dialogue_session"]


def test_stable_including_ties():
    idx = u.partner()
    alpha = idx.joint.alphabet
    shared = next(j for j, i in enumerate(idx.roots) if i == idx.roots[0] and j > 0)
    assert alpha.words[0] != alpha.words[shared]
    for group in (
        [3],
        [151645],
        [0, shared],
        list(u.STOPS),
        [345, 3, 55, *u.STOPS],
        [],
    ):
        a = torch.zeros((1, u.SIZE))
        a[0, group] = 2.0
        a[0, [151644, 151660, 151935]] = 10.0
        x = f.Pen()
        y = u.Surface()
        ready = f.reduce(a)
        assert ready.maximum.numel() == 2
        assert x.step(ready) == y.step(a[0].numpy())
        assert x.path == y.path
        assert x.finish().record() == y.finish().record()
    for bad in (-torch.inf, torch.nan, torch.inf):
        with pytest.raises(ValueError):
            f.Pen().step(f.reduce(a.fill_(bad)))
    with pytest.raises(ValueError):
        f.reduce(a.expand(3, -1))


def test_edited_mark():
    idx = u.partner()
    force = idx.joint.alphabet.spelling.cell("A").anonymous()

    def change(t, prefix, menu):
        return Edge(cell=force) if not len(prefix) else Edge(boundary="word")

    scores = torch.zeros((1, u.SIZE))
    scores[0, 95] = 5.0
    x = f.Pen(intervene=change)
    assert x.step(f.reduce(scores)) != 95
    assert x.finish().text == "A"


def observe(stream, ask, typed=False, n=5, **kw):
    rows = []
    marks = []
    z = stream.write(
        ask,
        limit=n,
        typed=typed,
        inspect=lambda k, t: rows.append(t.clone()),
        before_feedback=lambda k, m: marks.append(m),
        **kw,
    )
    return z.answer.record(), torch.cat(rows), marks


def test_steps(caller, prepared):
    speed = f.Reader(caller)
    assert speed.lock is caller.lock and speed.delta is caller.delta
    for page in (None, prepared):
        with caller.stream(page) as a, speed.stream(page) as b, speed.stream() as other:
            for typed in (True, False):
                before = observe(a, "Give the number.", typed)
                first = observe(b, "Give the number.", typed)
                observe(other, "Different text.", True, n=2)
                again = observe(b, "Give the number.", typed)
                assert (
                    first[0] == before[0] == again[0]
                    and first[2] == before[2] == again[2]
                )
                assert len(first[2]) == len(first[1])
                for comparison in (first, again):
                    torch.testing.assert_close(before[1], comparison[1], atol=0, rtol=0)


def test_authorized_intervention(caller, monkeypatch):
    # End the second step via the MODEL in this fixture. The edit channel
    # may change the first mark but may never issue a control.
    project = f.network.projector
    steps = []

    def close(model, x):
        y = project(model, x)
        steps.append(len(steps))
        if len(steps) % 2 == 0:
            y[0, u.STOPS[1]] = 5000.0
        return y

    monkeypatch.setattr(f.network, "projector", close)
    model = f.Reader(caller)
    alpha = u.partner().joint.alphabet
    edited = alpha.spelling.cell("B").anonymous()

    def override(t, prefix, menu):
        if t == 0:
            return Edge(cell=edited) if len(prefix) == 0 else Edge(boundary="word")
        return None

    with caller.stream() as a, model.stream() as b:
        left = observe(a, "A or B?", True, intervene=override)
        r = observe(b, "A or B?", True, intervene=override)
        assert left[0]["text"] == r[0]["text"] == "B"
        assert left[0] == r[0]
        left = observe(a, "Why?", True, follow=True)
        r = observe(b, "Why?", True, follow=True)
        assert left[0] == r[0]
        torch.testing.assert_close(left[1], r[1], atol=0, rtol=0)


def test_exception_releases(caller):
    model = f.Reader(caller)

    def reject(t, m):
        raise ValueError("cancel")

    with pytest.raises(ValueError, match="cancel"):
        model.answer("Read.", typed=True, before_feedback=reject)
    assert not model._running and not model.delta.in_use
    assert model.answer("OK?", typed=True, limit=1).answer.decisions
    model.delta = None
    with pytest.raises(ValueError):
        model.stream()
