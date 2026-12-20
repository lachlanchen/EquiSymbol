"""Uncached follow-ups must also reproduce earlier looks in the transformer."""

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save
import torch

from test_follow_ink_learning import tiny, scene
from equisymbol.visual_dialogue import (
    page_path as v,
    session,
    lookback,
    prompt,
    reading,
)


def book(p):
    frame = Image.fromarray(np.arange(15 * 13 * 3, dtype=np.uint8).reshape(13, 15, 3))
    return session.View(frame, p.planes[0], None, None)


def test_address_and_opaque_cut():
    source = book(scene()[0])
    eye = v.Trail.make(source, [[0.0, 0.1, 0.8, 0.1]])
    assert eye.grid == (1, 4)
    assert eye.box(0) == (7, 0, 12, 13)
    assert eye.box(0, pad=1) == (3, 0, 15, 13)
    mark = eye.cut(source.picture, 0)
    assert reading.restore(mark.assets()).spelling() is None
    g = mark.glyphs.cells[0]
    assert g.text is None and g.suggested is None and g.box is None
    assert source.picture.crop(eye.box(0)).convert("RGBA").tobytes() == g.rgba
    with pytest.raises(ValueError):
        eye.cut(Image.new("RGB", eye.size), 0)
    for x in (True, 0.5, -1, 1):
        with pytest.raises(ValueError):
            eye.box(x)
    with pytest.raises(ValueError):
        v.Trail.make(source, [[1.0, 1.0, 0.0, 0.0]])


def dispatch(s, p, past=None, code=362):
    rec = []

    def inject(i, scores):
        rec.append(scores.clone())
        scores[0, code if i == 0 else prompt.END] = 1.0e4

    with torch.inference_mode(), s.model.lock:
        a, h = s._generate(p, past, 3, None, None, inject)
    assert a.complete and len(a.feedback) == 2
    s.history = h
    return torch.cat(rec)


def test_follow_without_cache_recomputes_earlier_decisions(tmp_path):
    torch.manual_seed(43)
    trunk = tiny()
    update = lookback.Update(trunk)
    with torch.no_grad():
        update.look.write.weight.normal_(std=0.05)
        for branch in update.writer.deltas.values():
            branch.expand.normal_(std=0.005)
    base = session.Model(None, trunk, None)
    base.about = dict(edition="public", components={}, parameters=0)
    path = tmp_path / "test.safetensors"
    raw = save(update.state_dict())
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        v.attach(base, path, label="write", expected="f" * 64)
    m = v.attach(base, path, label="write", expected=v.sha256(raw).hexdigest())
    assert m.lock is base.lock
    p, _ = scene()
    with m.stream() as a, m.stream(reuse=False) as b:
        a.source = b.source = book(p)
        x = dispatch(a, p)
        y = dispatch(b, p)
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        assert a.trail.digest == b.trail.digest
        for i in (156, 221):
            assert a.history.looks == b.history.looks
            assert a.history.keys is not None and b.history.keys is None
            prev = a.history.content
            u = prompt.Prompt(prev.ids + (prompt.END, 198, 32, i), prev.planes)
            x = dispatch(a, u, a.history)
            y = dispatch(b, u)
            torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(
                a.trail.weights, b.trail.weights, rtol=1e-4, atol=1e-4
            )
        assert a.history.looks == (7, 8, 12, 13, 17, 18)
        a.forget()
        assert a.history is None
    assert a.trail is None and b.trail is None
    # No attached page, even for a photographed request.
    with m.stream() as a, base.stream() as b:
        torch.testing.assert_close(dispatch(a, p), dispatch(b, p), rtol=0, atol=0)
        assert a.trail is None and not m.update.writer.in_use
