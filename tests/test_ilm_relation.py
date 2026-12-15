from hashlib import sha256
import numpy as np
import pytest
from safetensors.torch import save
import torch
from radial.ilm import point, relation
from radial.ilm.relation import Relation, linked
from radial.ilm.language import Input
from radial.ilm.paired import Reader
from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph


def data():
    torch.manual_seed(604217)
    x = torch.randint(256, (2, 39, 268), dtype=torch.uint8)
    g = torch.tensor([[0] * 3 + [4] * 16 + [7] * 10 + [-1] * 10, [3] * 38 + [-1]])
    q = torch.randint(256, (2, 3, 37, 268), dtype=torch.uint8)
    lengths = torch.tensor([[22, 18, 8], [15, 25, 6]])
    return point.Field(x, g), point.Request(q, lengths)


def test_targets_are_original_positions():
    field, request = data()
    m = Relation()
    out = m(field, request)
    assert out.logits.shape == (2, 3, 2, 39 * 32 + 1)
    assert out.logits[0, :, :, 3:32].isneginf().all()
    assert out.logits[..., 32 * 38 : -1].isneginf().all()
    net = linked(out.logits, field.lines)
    assert net.factor[:, 0].tolist() == [4, 2]
    pos = torch.tensor([[[0, 32], [-2, -2], [128, -1]], [[128, 0], [-1, -1], [-2, -2]]])
    assert net.log_prob(pos)[1, 1] == 0
    assert torch.allclose(net.marginals().sum(-1), torch.ones_like(pos, dtype=torch.float32), atol=2e-6)
    value = net.loss(pos)
    value.backward()
    for k, p in m.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, k


@torch.no_grad()
def test_visibility_and_context():
    field, q = data()
    m = Relation().eval()
    h = m(field, q).logits
    v = m.field(field)
    assert torch.equal(h, m.read(v, field.lines, q).logits)
    q.glyphs[0, 0, 22:] = 0
    q.glyphs[0, 1] = 0
    field.page[0, 29:] = 255
    after = m(field, q).logits
    assert torch.equal(h[:, [0, 2]], after[:, [0, 2]])
    assert not torch.equal(h[0, 1], after[0, 1])
    assert torch.equal(h[1], after[1])
    field.page[0, 0] = 0
    changed = m(field, q).logits
    assert not torch.equal(changed[0, 0], after[0, 0])
    assert torch.equal(changed[1], after[1])
    alone = m(
        point.Field(field.page[:1, :29], field.lines[:1, :29]),
        point.Request(q.glyphs[:1, :1, :22], q.lengths[:1, :1]),
    )
    torch.testing.assert_close(
        alone.logits[..., :-1], changed[:1, :1, :, : 29 * 32], atol=2e-5, rtol=1e-5
    )
    torch.testing.assert_close(alone.logits[..., -1], changed[:1, :1, :, -1], atol=2e-5, rtol=1e-5)


def test_prompt():
    press = Input("trained")
    x = "查找年份：Ada Lovelace"
    native = press.stream(x)
    raw = Pieces.external([x.encode()[:2], x.encode()[2:]])
    v, ink, k = relation.pack(press, [x, native.blind(), native.visual, raw])
    assert len(v) == 4 and len(set(k.tolist())) == 1 and all(np.array_equal(ink[0], z) for z in ink)
    with pytest.raises(ValueError):
        relation.pack(press, [])
    with pytest.raises(ValueError):
        relation.pack(press, ["a" * 81])


@torch.no_grad()
def test_load_and_original_cells(tmp_path):
    torch.manual_seed(17)
    m = Relation()
    assert sum(p.numel() for p in m.parameters()) < 110000
    # Make explicit refusal competitive, then exercise the opposite branch
    # by conditioning on a singleton image with no Unicode name.
    unknown = Glyph(2, 1, bytes([2, 6, 10, 0, 99, 20, 44, 180]))
    m.decline.weight.zero_()
    m.decline.bias.fill_(200.0)
    r = Reader(m)
    assertion = r.page(Folio((unknown,))).ask("Which year?")
    for z in [assertion.first, assertion.second]:
        assert z.position is None and z.answer is None and z.absent_probability == 1.0
    m.decline.bias.fill_(-100.0)
    field = r.page(Folio((unknown,)))
    both = field.compare(["Year?", "年份？"])
    for x in both.decode() + both.decode(together=False):
        for z in (x.first, x.second):
            assert z.verify(field.tape) and z.position == (0, 1)
            assert z.answer.projection.text is None
            assert Folio.read(z.answer.png()).cells[0].rgba == unknown.rgba
    assert len(field.many(["name"] * 11)) == 11
    blob = save(m.state_dict())
    file = tmp_path / "m.safetensors"
    file.write_bytes(blob)
    recovered = Reader.load(file, sha256(blob).hexdigest())
    x = Input("trained").stream("One year, two answers")
    for parent, restored in ((r.read("Name?", x), recovered.read("Name?", x)),):
        assert parent.source == restored.source and parent.request == restored.request
        assert parent.log_probability == restored.log_probability
        assert parent.first.position == restored.first.position
        assert parent.answer.png() == restored.answer.png()
    with pytest.raises(ValueError):
        Reader.load(file, "0" * 64)
