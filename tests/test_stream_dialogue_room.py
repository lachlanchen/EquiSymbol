from threading import RLock
from types import SimpleNamespace
import json
import pytest
import torch

from radial.stream_dialogue_room import Room, Offset, Dialogue, Decoder
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, Glyph
from research.stream_foreign_material import lexicons


@pytest.fixture(scope="module")
def language():
    transformers = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    cfg = transformers.Qwen3VLTextConfig(
        hidden_size=256,
        intermediate_size=384,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=151648,
        rope_scaling={"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(42)
    small = transformers.Qwen3VLTextModel(cfg).eval().requires_grad_(False)
    native, other = lexicons()
    return small, SimpleNamespace(guard=RLock(), joint=native, partner=SimpleNamespace(channel=other))


@pytest.mark.parametrize("variant", ("direct", "small", "handles"))
def test_anonymous(language, tmp_path, variant):
    # A tiny decoder fixture tests intervention and transfer only, never ability.
    net, agent = language
    torch.manual_seed(32)
    extension = Dialogue(net.config, variant).eval().requires_grad_(False)
    if not extension.handles:
        extension.gate.bias.fill_(50.0)
    a = Glyph(2, 1, bytes.fromhex("aa11ff00ffffffff"), suggested="K")
    b = Glyph(2, 1, bytes.fromhex("ff11aa00ffffffff"), suggested="K")
    ink = Folio((a, b, a))
    raw = dumps(agent.joint.encode(ink))

    def sensor(x):
        assert len(x) in (1, 2) and x.shape[1:] == (48, 48)
        return torch.zeros(len(x), extension.dim)

    room = Room(agent, sensor, Decoder(net, extension), variant, {})
    changes = []
    tape = loads(raw, agent.joint)
    call = room.render(tape, "image", limit=2, notify=lambda s, g: changes.append((s, g)))
    assert len(call.source) == 2 and len(call.occurrences) == 3 and len(changes) == len(call.steps)
    if variant == "handles":
        assert not any(v for s, v in changes)
        with pytest.raises(ValueError):
            room.render(tape, "image", limit=1, edit=Offset(1, 32))
        return
    for target, word in [(1, b), (0, a)]:
        out = room.render(tape, "image", limit=2, edit=Offset(target, 32))
        assert out.result.addresses == (target, target) and out.result.stop == "cap"
        assert out.visual.cells[0].rgba == word.rgba and out.visual.cells[0].text is None
        location = tmp_path / str(target)
        out.write(location, agent.joint)
        assert json.loads((location / "trace.json").read_bytes())["addresses"] == [target, target]
        restored = loads((location / "answer.eqg").read_bytes(), agent.joint)
        reuse = room.render(restored, "image", limit=2)
        assert (
            len(reuse.source) == 1
            and reuse.result.addresses == (0, 0)
            and reuse.visual.fingerprint == out.visual.fingerprint
        )
