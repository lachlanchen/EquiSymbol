"""Exercise real tokenizer, glyph carriers and raster feedback without a release."""

from pathlib import Path
import numpy as np
import pytest
import torch

from test_visual_library import sign
from equisymbol.visual_dialogue import inline as m, volume as v
from radial.stream_visible_law import Edge

pytest_plugins = ["test_visual_dialogue_session"]
pytestmark = pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").exists(),
    reason="Requires local vocabulary",
)


@pytest.fixture(scope="module")
def table():
    return v.Table("Field", (sign(0, "Title"), sign(1, "History"), sign(2, "Size")))


def drive(i):
    logits = np.full(m.surface.STOPS[-1] + 1, -1000.0, dtype=np.float32)
    logits[i] = 10
    return logits


def test_closed_seam():
    ids = m.ports()
    assert len(ids.pictures) == 9 and len(ids.unused) == 13
    alphabet = m.surface.partner().joint.alphabet
    for t in (
        "1234567890 水",
        "𠮷",
        "e\u0301",
        "\U0010ffff",
        "9\u0000\n",
        "١٢",
        "naïve🙂",
    ):
        assert not set(alphabet.encode(t)) & set(ids.unused)
    with pytest.raises(ValueError):
        m.Ports.bind(alphabet.words + (b"\xfd.",))


@pytest.mark.parametrize("arm", m.ARMS)
def test_law(arm):
    ids = m.ports()
    z = torch.randn(4, m.surface.SIZE, dtype=torch.float32, requires_grad=True)
    gate = torch.tensor([1.0, -1.0, -90.0, 90.0], requires_grad=True)
    n = torch.tensor([6, 2, 9, 5])
    s = m.scores(z, gate, n, arm, ids)
    y = torch.tensor([ids.pictures[4], ids.digits[2], ids.pictures[3], ids.digits[2]])
    torch.nn.functional.cross_entropy(s, y).backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(gate.grad).all()
    assert gate.grad[0] < 0 and gate.grad[2] < 0 and gate.grad[3] > 0
    for b, k in enumerate(n.tolist()):
        pr = s[b].double().softmax(0)
        for j, (d, p) in enumerate(zip(ids.digits, ids.pictures, strict=True)):
            assert bool(pr[p]) == (j < k)
            if j < k:
                assert (s[b, p] - s[b, d]).item() == pytest.approx(
                    gate[b].item(), abs=1e-5
                )
        if arm == "split":
            base = z[b, : s.shape[1]].clone()
            base[list(ids.unused)] = -torch.inf
            base[151644] = -torch.inf
            merged = pr.clone()
            merged[list(ids.digits)] += pr[list(ids.pictures)]
            merged[list(ids.pictures)] = 0
            torch.testing.assert_close(
                base.double().softmax(0), merged, atol=5e-9, rtol=1e-5
            )


def test_feedback_hook(caller):
    ids = m.ports()
    layer = caller.trunk.language_model.embed_tokens
    data = torch.tensor([[ids.pictures[3], ids.digits[3], 50]])
    orig = layer(data)
    with pytest.raises(ArithmeticError):
        with ids.entered(caller.trunk):
            tagged = layer(data)
            torch.testing.assert_close(tagged[:, 0], orig[:, 0] + orig[:, 1])
            assert torch.equal(tagged[:, 1:], orig[:, 1:])
            raise ArithmeticError
    assert torch.equal(layer(data), orig)


def test_stream(table):
    ids = m.ports()
    p = m.Pen(table)
    got = []
    codes = p.index.joint.alphabet.encode("hěn 好 23")
    seq = [ids.pictures[2], *codes, ids.pictures[0], m.prompt.END]

    def receive(i, stroke):
        assert i == len(p.feedback)
        got.append(stroke.boundary)

    assert [p.step(drive(k), before_feedback=receive) for k in seq] == seq
    item = p.finish()
    assert item.valid and item.stop == "close"
    assert got == ["picture"] + ["word"] * len(codes) + ["picture", "close"]
    assert item.parts[1]["text"] == "hěn 好 23"
    assert (
        item.packet.ink.cells[0] == table.rows[2].ink
        and item.packet.ink.cells[-1] == table.rows[0].ink
    )
    assert len(item.packet.unidentified) == 2
    with pytest.raises(ValueError):
        p.step(drive(10))


def test_intervene(table):
    p = m.Pen(table)
    ids = p.ids

    def edit(prefix, menu):
        if not len(prefix):
            return Edge(table.rows[0].ink)

    z = drive(ids.pictures[2])
    assert p.step(z, intervene=edit) == ids.pictures[0]
    p.step(drive(m.prompt.PAD))
    assert p.finish().parts[0]["mark"] == table.rows[0].ink.digest


def test_invalid_text_cannot_join_through_picture(table):
    p = m.Pen(table)
    alphabet = p.index.joint.alphabet
    raw = "水".encode()
    for k in [
        alphabet.lookup[raw[:1]],
        p.ids.pictures[0],
        *[alphabet.lookup[bytes([x])] for x in raw[1:]],
        m.prompt.END,
    ]:
        p.step(drive(k))
    out = p.finish()
    assert not out.valid and [d.get("text") for d in out.parts] == [None, None, None]
    assert out.parts[0]["bytes"] == raw[:1].hex()


def test_same_visible_picture_different_boundaries():
    ids = m.ports()
    ink = m.surface.partner().joint.alphabet.action(ids.digits[0]).cells[0].anonymous()
    table = v.Table("Tiny", (v.Slot("Digit", "Digit", ink, ({"test": True},)),))
    p = m.Pen(table)
    assert p.step(drive(ids.pictures[0])) == ids.pictures[0]
    assert p.step(drive(ids.digits[0])) == ids.digits[0]
    p.step(drive(m.prompt.END))
    out = p.finish()
    assert out.packet.ink.cells == (ink, ink)
    assert out.parts[0]["mark"] == ink.digest and out.parts[1]["text"] == "1"
    assert out.path[0].boundary != out.path[1].boundary


def test_ambiguous_ties_and_limit(table):
    pen = m.Pen(table)
    z = drive(pen.ids.pictures[2])
    z[pen.ids.digits[0]] = 10
    assert pen.step(z) == pen.ids.digits[0]
    assert pen.path[0].ties == 2 and pen.finish().stop == "cap"
    with pytest.raises(ValueError):
        pen.propose(np.full_like(z, np.nan))


def test_run(caller, table):
    writer = m.Writer(caller.trunk, "split", blocks=1, rank=4).eval()
    q = m.prompt.Plane.prepare(caller.proc, v.strip("What?"), m.prompt.ASK)
    page = m.prompt.Plane.prepare(caller.proc, table.render()[0], m.prompt.PAGE)
    seen = []
    (a,) = m.generate(
        caller.trunk,
        caller.proc,
        writer,
        [(q, page, table)],
        limit=3,
        before_feedback=lambda i, j, g: seen.append((i, j, g)),
    )
    assert [(0, j, g) for j, g in enumerate(a.path)] == seen
    assert not writer.update.in_use
