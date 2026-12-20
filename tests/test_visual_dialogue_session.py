"""Test causal reuse with minimal random weights and full production vocabulary."""

import pytest
from pathlib import Path
import torch
from PIL import Image, ImageDraw

from test_visual_trace import tiny
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import session as s, prompt, layout, ink
from radial.ilm.tokens import lexicon, Pieces


@pytest.fixture(scope="module")
def caller():
    from research.printed_questions.prepare import processor

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Local tokenizer required")
    proc = processor()
    trunk = tiny()
    model = s.network.Update(trunk, blocks=1, rank=4).eval().requires_grad_(False)
    with torch.no_grad():
        for u in model.deltas.values():
            u.expand.normal_(std=0.02)
    return s.Model(proc, trunk, torch.nn.Identity().eval(), delta=model, name="random")


@pytest.fixture
def prepared():
    x = Image.new("RGB", (160, 87), "white")
    ImageDraw.Draw(x).ellipse((24, 18, 59, 46), fill="black")
    return s.layout.Page.take(x, [s.layout.Place((19, 12, 65, 50), 0, 0.9)])


def test_fresh_or_reused(caller):
    q = Pieces.external([b"what ", b"is it?"])
    packet = Carrier.make(lexicon(), ink.typeset(q))
    with caller.stream("Cell 101A") as page:
        addr = page.head.n
        keys = page.head.keys.layers[0].keys.clone()
        responses = []
        for query in (q, packet, "what is it?"):
            emitted = page.write(query, limit=3)
            assert emitted.reused == addr
            responses.append(emitted.answer.record())
        assert torch.equal(page.head.keys.layers[0].keys, keys)
        assert page.head.keys.get_seq_length() == addr
    raw = caller.answer(q, page="Cell 101A", limit=3)
    assert responses == [raw.answer.record()] * 3
    assert not raw.reused
    with pytest.raises(ValueError):
        page.write("closed")


def test_follow_up_before_and_after_edit(caller, prepared, monkeypatch):
    original = s.network.projector
    cases = []

    def choose_end(model, h):
        z = original(model, h)
        # Force a one-word reply only in this fixture. The hidden states
        # retain the actual causal history, which is what we test.
        cases.append(h.clone())
        z[:, prompt.END if len(cases) % 2 == 0 else 19] = 5000
        return z

    monkeypatch.setattr(s.network, "projector", choose_end)
    with caller.stream(prepared) as page:
        first = page.write("Describe it.", typed=True, limit=3)
        assert first.answer.complete
        content = page.history.content
        before = page.head
        stale = page.history
        response = page.write("Why?", follow=True, limit=3)
        assert response.reused == len(content.ids)
        observed = cases.copy()
        cases.clear()
        with caller.stream(prepared, reuse=False) as compare:
            compare.write("Describe it.", typed=True, limit=3)
            compare.write("Why?", follow=True, limit=3)
            for new, old in zip(cases, observed, strict=True):
                torch.testing.assert_close(new, old, atol=1e-5, rtol=1e-5)
        original_hash = page.source.hash
        page.replace({0: None})
        assert page.history is None and page.source.hash != original_hash
        assert page.head.n == before.n
        _, fresh, _ = page.request("Why?")
        with pytest.raises(ValueError):
            before.attach(fresh)
        with pytest.raises(ValueError):
            stale.attach(fresh)
        with pytest.raises(ValueError):
            page.write("Why?", follow=True)
        assert page.write("Describe it.", typed=True).answer.complete
        page.forget()
        assert page.head and not page.history


def test_two_pictures_use_reassembled_plane(caller, prepared, monkeypatch):
    seen = []

    def fake(_, image):
        seen.append(ink.visual_hash(image))
        return layout.Page.take(image, [])

    monkeypatch.setattr(layout, "read", fake)
    page = layout.png(prepared.render())
    req = layout.png(ink.snapshot("How many?"))
    test = prompt.request(caller.proc, req, page=page)
    with caller.stream(page) as client:
        _, real, _ = client.request(req)
        assert real.ids == test.ids
        assert len(seen) == 2 and real.planes[0].length > 0
        assert all(
            torch.equal(a.values, b.values)
            for a, b in zip(real.planes, test.planes, strict=True)
        )
        with pytest.raises(ValueError):
            client.quote(req)

        def observe(*args):
            with pytest.raises(RuntimeError):
                client.replace({0: None})

        assert client.write(req, limit=1, before_feedback=observe)
