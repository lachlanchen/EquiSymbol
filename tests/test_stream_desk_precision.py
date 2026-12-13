"""Precision and preservation of the live decoding path."""

from types import SimpleNamespace

import pytest
import torch

from radial.stream_codec import V
from radial.stream_desk_precision import Checked, precise
from radial.stream_illustrated_writer import Track
from radial.stream_visible_desk import drawing_reply


def fixture():
    # Accumulating many small contributions to one large mode.
    words = torch.zeros(1, V)
    words[0, 0] = 15.27
    field = torch.zeros(1, 2)
    gate = torch.tensor([-27.0485])
    ids = torch.zeros(1, 2, dtype=torch.long)
    return SimpleNamespace(basis=torch.eye(2)), SimpleNamespace(
        words=words, field=field, gate=gate, ids=ids, slots=torch.tensor([[0, 1]])
    )


def test_word_verification_keeps_producer_values():
    keys, scores = fixture()
    down = (-scores.gate.double()).sigmoid()
    picked = torch.tensor([0])
    p = down * scores.words.double().softmax(-1)[:, 0]
    logp = p.log().float()
    track = Track(None, None)
    precise(track.observe)(0, keys, scores, picked, logp)
    assert scores.words.dtype == logp.dtype == torch.float32
    assert track.state[0].action == 0 and track.state[0].logp == logp.item()
    with pytest.raises(ArithmeticError):
        precise(track.observe)(1, keys, scores, picked, logp - 1e-3)
    assert len(track.state) == 1


def test_repeated_image_path_does_not_cast():
    keys, scores = fixture()
    scores.gate[0] = 0
    t = Track(None, None)

    def observe(i, k, s, u, v):
        assert s is scores and v.dtype == torch.float32
        t.observe(i, k, s, u, v)

    precise(observe)(0, keys, scores, torch.tensor([V]), torch.tensor([0.5]).log())
    assert t.state[0].action == V


def test_intervention_changes_real_adapter_but_does_not_patch_weights():
    obj = SimpleNamespace(adapter="model")
    obj.generate = lambda prompt, observe=None, **kw: (prompt, obj.adapter, observe, kw["wire"])
    mod = SimpleNamespace(decoder=lambda: obj, tag="same")
    wrapper = Checked(mod)
    real = wrapper.decoder()
    real.adapter = ("intervene", real.adapter)
    assert wrapper.tag == "same"
    assert real.generate("p", wire="original") == ("p", ("intervene", "model"), None, "original")


@pytest.mark.parametrize("policy", ["mass", "path"])
def test_no_made_up_visual_alternatives_when_retaining_input(monkeypatch, policy):
    from radial import stream_drawing_desk as library

    link = (object(), SimpleNamespace(accepted=False))
    sentinel = object()
    desk = SimpleNamespace(optical_decoders={"reference": None})
    monkeypatch.setattr(library, "compose", lambda *args: sentinel)
    q = dict(route="reference", visible=policy)
    assert drawing_reply(desk, link, object(), q, None) is sentinel
    for invalid in (dict(choices=[{}]), dict(visible="bogus"), dict(bias={}), dict(values=[])):
        with pytest.raises(ValueError):
            drawing_reply(desk, link, object(), q | invalid, None)
