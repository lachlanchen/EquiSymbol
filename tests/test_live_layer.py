"""Interleave changing image widths and complete follow-ups, with nonzero updates."""

import pytest
import torch

from test_follow_ink_learning import tiny, scene
from test_follow_ink_page import book
from equisymbol.visual_dialogue import (
    live_layer,
    session,
    page_path,
    prompt,
    lookback,
    network,
)


def owners():
    torch.manual_seed(1200395)
    t = tiny()
    u = lookback.Update(t)
    with torch.no_grad():
        u.look.write.weight.normal_(std=0.05)
        for branch in u.writer.deltas.values():
            branch.expand.normal_(std=0.005)
    base = session.Model(None, t, None)
    base.about = dict(edition="public", components={}, parameters=0)
    eager = page_path.Model(
        base, u.eval().requires_grad_(False), label="follow", pin="synthetic"
    )
    return eager, live_layer.Reader(eager)


def test_writing_cache_and_visual_trace(monkeypatch):
    original, fast = owners()
    idle = fast.program
    reference = network.projector
    seq = []

    def synthetic(t, h):
        z = reference(t, h).clone()
        # For a small untrained transformer make a known three-step history.
        # Compare the entire unmodified vector before supplying the next input.
        seq.append(z.clone())
        z[:, (82, 83, prompt.END)[len(seq) - 1]] = 1.0e4
        return z

    monkeypatch.setattr(network, "projector", synthetic)

    @torch.inference_mode()
    def step(reader, p):
        seq.clear()
        a, h = reader._generate(
            p, reader.history if reader.reuse else None, 3, None, None, None
        )
        assert a.complete and len(seq) == 3
        reader.history = h
        return torch.cat(seq), a.raw, reader.trail.digest if reader.trail else None

    for cache in (True, False):
        a, b = scene(4)[0], scene(9)[0]
        with original.stream(reuse=cache) as x, fast.stream(
            reuse=cache
        ) as v, original.stream(reuse=cache) as y, fast.stream(reuse=cache) as w:
            x.source = v.source = book(a)
            y.source = w.source = book(b)
            for j in range(3):
                for r, s, p in [(x, v, a), (y, w, b)]:
                    if j:
                        p = prompt.Prompt(
                            r.history.content.ids + (prompt.END, 198, 43, j), p.planes
                        )
                    u, ans, trace = step(r, p)
                    z, out, replay = step(s, p)
                    assert torch.equal(u, z)
                    assert ans == out and trace == replay and trace is not None
                    assert s.history.looks == r.history.looks
                    assert s.trail.grid == (1, p.planes[0].length)
                    assert fast.program is idle
            assert w.trail.digest != v.trail.digest
        with fast.stream() as x, original.stream() as y:
            u, ans, trace = step(x, a)
            z, out, replay = step(y, a)
            assert torch.equal(u, z) and trace is replay is None and ans == out


def test_callback_exception_releases_document():
    original, fast = owners()
    p = scene()[0]

    def interrupt(i, v):
        raise LookupError("stop")

    program = fast.program
    with torch.inference_mode(), fast.stream() as reader:
        reader.source = book(p)
        with pytest.raises(LookupError):
            reader._generate(p, None, 3, interrupt, None, None)
        assert fast.program is program and not fast._running
        assert not original.update.writer.in_use
        y, _ = reader._generate(p, None, 3, None, None, None)
        assert reader.trail.weights.shape == (len(y.feedback), 4)
    with pytest.raises(ValueError):
        live_layer.Reader(fast)
    fast.update.train()
    with pytest.raises(ValueError):
        fast.stream()
