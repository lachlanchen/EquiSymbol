"""The numerical address cannot drive the mark callback."""

from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import torch
import pytest

from radial.stream_actions import Spellings, Alphabet
from radial.stream_codec import END, StreamCodec
from radial.stream_folio import Folio, Glyph
from radial.stream_local_words import realize
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible_law import Index
from radial.stream_visible_decode import Project, Pen, Reply, export, original_at
from radial.stream_exchange import loads


@pytest.fixture(scope="module")
def index():
    codec = StreamCodec.load(Path("models/glyph-stream/bytes.json"))
    return Index(Joint(Alphabet.native(Spellings(Tiles.load()), codec)), (END,))


def test_native_mixed(index, tmp_path):
    # All names are supplied by actual pixels.
    bank = Folio((Glyph(2, 2, bytes(range(16))), Glyph(1, 1, bytes([234, 56, 75, 21]))))
    lex = index.joint.alphabet
    path = index.book(bank)
    logs = []

    def callback(t, impression):
        assert len(pen.feedback) == t
        assert all(g.text is None for g in impression.surface.cells)
        logs.append(impression)

    pen = Pen(path, output=callback)

    def no():
        raise AssertionError("Cannot select original token before the ink")

    lexical = torch.full((1, END + 1), -15.0)
    scores = SimpleNamespace(
        words=lexical,
        gate=torch.tensor([6.0]),
        ids=torch.tensor([[1, 0, 1]]),
        slots=torch.log(torch.tensor([[0.29, 0.42, 0.29]])),
        best=no,
    )
    adapter = Project(SimpleNamespace(score=lambda: scores), pen)
    assert adapter.score().best()[0].item() == index.joint.start + 1
    scores.gate.fill_(-8.0)
    for c in lex.encode(" 山\n𒀭") + (END,):
        lexical.fill_(-25.0)
        lexical[0, c] = 5.0
        got, logp = adapter.score().best()
        assert got.item() == c and logp.item() == pytest.approx(pen.ink[-1].logp)
    result = realize(index.joint, bank, pen.feedback)
    pen.verify(result)
    assert result.stop == "eos" and result.raw == "\ufffc 山\n𒀭"
    assert tuple(logs) == tuple(pen.ink)
    with pytest.raises(ArithmeticError):
        pen.verify(replace(result, actions=result.actions[:-1]))
    response = Reply(result, (), bank, tuple(logs), "fixture")
    saved = tmp_path / "ink"
    export(SimpleNamespace(native=True, joint=index.joint), response, saved)
    assert (
        Folio.read((saved / "actions-1.png").read_bytes()).fingerprint == response.physical().fingerprint
    )
    assert Folio.read((saved / "answer-1.png").read_bytes()).fingerprint == response.visual.fingerprint
    tape = loads((saved / "answer.eqg").read_bytes(), index.joint)
    assert index.joint.read(tape).cells.fingerprint == response.visual.fingerprint


def test_two_readers_same_decision_api(index):
    a, b = Glyph(3, 1, bytes(range(12))), Glyph(3, 1, bytes(reversed(range(12))))
    book = index.book(Folio((a, b)))
    scores = SimpleNamespace(
        logits=torch.zeros((1, END + 1)),
        gate=torch.tensor([-700.0]),
        objects=torch.tensor([[0, 0, 1]]),
        slots=torch.tensor([[1.0, 2.0, -800.0]]),
    )
    pen = Pen(book, visit=original_at(0, b))
    pick, logp = pen.choose(scores)
    assert pick.item() == index.joint.start + 1 and logp.item() < -1500
    assert pen.ink[0].surface.cells[0].rgba == b.rgba
    with pytest.raises(ValueError, match="outside"):
        Pen(book, visit=original_at(0, Glyph(1, 1, b"\0" * 4))).choose(scores)
    pen2 = Pen(index.book())
    scores.gate = None
    assert pen2.choose(scores)[0].item() == 0


def test_native_through_real_pointer_session(index, monkeypatch):
    from threading import RLock
    from radial.stream_illustrate import Edition
    from radial.stream_interleaved import Adapter, Scores
    from radial.stream_language import StreamLM, LanguageConfig
    from radial.stream_illustrated_writer import Illustrator
    from radial.stream_visible_decode import Writer
    import radial.stream_illustrated_writer as using

    torch.manual_seed(148000)
    network = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=64))
        .eval()
        .requires_grad_(False)
    )
    module = Edition(network.cfg, Adapter(network.cfg, 8), copy=True)
    agent = SimpleNamespace(
        joint=index.joint, model=SimpleNamespace(language=network, shelf=True), guard=RLock()
    )
    ink = Folio((Glyph(2, 2, bytes(range(16))), Glyph(2, 2, bytes(range(2, 18)))))
    monkeypatch.setattr(using, "measure", lambda model, cells, views: (torch.zeros(len(cells), 8), None))
    actor = Illustrator(agent, module, SimpleNamespace(model=None, views=1), "pointer")
    writer = Writer(actor)
    control = writer.render(ink, "say", limit=8, policy="ordinary")

    def no(self):
        raise AssertionError("Bypassed the physical law")

    monkeypatch.setattr(Scores, "best", no)
    measured = writer.render(ink, "say", limit=8)
    assert measured.result == control.result
    changed = writer.render(ink, "say", limit=4, visit=original_at(0, ink.cells[1]))
    assert changed.visual.cells[0].rgba == ink.cells[1].rgba and changed.ink[0].steps[0].edited


def test_assisted_decoder_reaches_pen_before_selecting_feedback(index, monkeypatch):
    from threading import RLock
    from radial.stream_dialogue_room import Room, Dialogue, Decoder
    from radial.stream_foreign import Probabilities
    from radial.stream_visible_decode import Writer

    module = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    cfg = module.Qwen3VLTextConfig(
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
    torch.manual_seed(128)
    net = module.Qwen3VLTextModel(cfg).eval().requires_grad_(False)
    agent = SimpleNamespace(
        guard=RLock(),
        joint=index.joint,
        partner=SimpleNamespace(channel=Joint(Alphabet.qwen(index.joint.alphabet.spelling))),
    )
    ext = Dialogue(net.config, "small").eval().requires_grad_(False)
    aa = Glyph(2, 1, bytes(range(8)))
    bb = Glyph(2, 1, bytes(reversed(range(8))))
    source = Folio((aa, bb, aa))
    actor = Room(agent, lambda x: torch.zeros(len(x), ext.dim), Decoder(net, ext), "small", {})
    writer = Writer(actor)
    control = writer.render(source, "Test", limit=4, policy="ordinary")

    def no(self):
        raise AssertionError("Cannot choose an action before making the picture")

    monkeypatch.setattr(Probabilities, "best", no)
    full = writer.render(source, "Test", limit=4)
    assert full.result == control.result
    changed = writer.render(source, "Test", limit=4, visit=original_at(0, bb))
    assert changed.result.addresses[0] == 1 and changed.visual.cells[0].rgba == bb.rgba
    assert writer.writer.decoder.reader is ext
