"""Local training law, visibility checks and artefact transport."""

import dataclasses
import numpy as np
from PIL import Image
import pytest
import torch
from radial import (
    stream_edges as edges,
    stream_selection_input as surface,
    stream_visual_selection as model,
)
from radial.stream_folio import Folio, Glyph
from research.stream_mixed_material import language


@pytest.fixture(scope="module")
def vocab():
    return language()


def test_first_split_and_last_token(vocab):
    c, j = vocab
    p = surface.Palette(j)
    ask = "𨞩问English!"
    photo = Glyph.from_image(Image.new("RGBA", (45, 17), (2, 4, 8, 122)), text="猫", suggested="猫")
    q = p.encode(j.alphabet.spelling.render(ask.encode()))
    x = surface.as_query(surface.spelling(c), p, q, (p.add(photo),))
    assert p.identities[x.visual[-1, 0]] is None
    assert x.words[x.visual[-1, 1]] == surface.GLYPH
    assert x.visual[-1, 2] == 0
    assert x.visual[0, 1] == 4 + len(c.encode("𨞩"))
    assert tuple(x.words[5:-1]) == tuple(c.encode(ask))
    for i, (a, place, off) in enumerate(x.visual[:-1]):
        proj = c.project(ask)
        s, e = proj.spans[place - 5]
        assert s <= i < e and off % 256 == i - s and off // 256 == e - 1 - i
    with pytest.raises(ValueError):
        surface.as_query(surface.spelling(c), p, q * 200)


def test_packet_distance_and_repair():
    rows = [edges.Edges(i, k) for i, k in [(0, 1), (0, 8), (4, 8), (36, 4), (864, 96), (1023, 1)]]
    for i, r in enumerate(rows):
        p = r.pack()
        assert len(p) == 288 and edges.Edges.receive(p) == (r, (0, 0))
        assert int(r.expanded().sum()) == 131072
        for m in rows[:i]:
            assert (m.expanded() != r.expanded()).sum() == 131072
        a = np.unpackbits(np.frombuffer(p, dtype="u1"))
        a[:511] ^= 1
        a[-63:] ^= 1
        assert edges.Edges.receive(np.packbits(a).tobytes()) == (r, (511, 63))
        a[-64] ^= 1
        with pytest.raises(ValueError):
            edges.Edges.receive(np.packbits(a).tobytes())
    with pytest.raises(ValueError):
        edges.Edges(960, 96)
    with pytest.raises(ValueError):
        edges.Edges(True, 1)


def test_response_is_unnamed_rgba(vocab):
    _, j = vocab
    unusual = Glyph.from_image(Image.new("RGBA", (22, 36), (47, 57, 53, 71)), suggested="A", text="A")
    sig = edges.Edges(0, 2)
    raw = Folio((unusual, j.alphabet.spelling.cell("山"), unusual))
    x, _ = edges.Edges.receive(sig.pack())
    out, _ = j.transfer(x.subset(raw))
    assert out.cells.cells[0].text is None
    assert out.cells.cells[0].rgba == unusual.rgba and out.cells.project() == "\ufffc山"


def test_run_directions():
    rng = np.random.default_rng(39)
    for right in (1, 2, 3, 5, 8, 9, 13, 16):
        shapes = torch.tensor(rng.integers(0, 4, (3, 32)))
        shapes[0, 16 : 16 + right] = shapes[0, :right]
        questions = torch.tensor([[right], [1], [3]])
        if right < 3:
            questions[2] = right
        lens = torch.tensor([[32], [15], [22]])
        result = model.cross(shapes, questions, lens, right)
        for i, seq in enumerate(shapes.tolist()):
            q, n = int(questions[i, 0]), int(lens[i, 0])
            ref = torch.zeros(32, 8)
            for j, k in enumerate((1, 2, 4, 8)):
                for a in range(q - k + 1):
                    for b in range(q, n - k + 1):
                        if 0 not in seq[a : a + k] and seq[a : a + k] == seq[b : b + k]:
                            ref[a, 2 * j] = ref[b, 2 * j] = ref[a + k - 1, 2 * j + 1] = ref[
                                b + k - 1, 2 * j + 1
                            ] = 1
            torch.testing.assert_close(ref, result[i])


def test_all_intervals_and_alias_gradient():
    rng = np.random.default_rng(849102)
    n, t = 102, 112
    raw = torch.tensor(rng.normal(size=(1, t, t)), dtype=torch.float32, requires_grad=True)
    start, end = torch.randn(1, t), torch.randn(1, t)
    length = torch.randn(96)
    z = model.intervals(start, end, raw, length, torch.tensor([[2]]), torch.tensor([[n]]))
    target = surface.intervals([5] * 100, [5] * 4, 2)
    assert len(target) == 97
    js = torch.tensor([target.tolist() + [-1]])
    loss = model.objective(z, js)[0]
    ref = torch.full_like(z, -torch.inf)
    for i in range(2, n):
        for k in range(min(n - i, 96)):
            ref[0, i * 96 + k] = start[0, i] + end[0, i + k] + raw[0, i, i + k].detach() + length[k]
    torch.testing.assert_close(ref, z)
    probs = ref[0].double().softmax(0)
    assert abs(loss.item() + torch.log(probs[target].sum()).item()) < 1e-5
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    assert int((raw.grad < 0).sum()) == 97


def test_modes_no_leakage():
    torch.manual_seed(6123)
    s = surface.Query(np.zeros(4, "i4"), np.array([[1, 0, 0], [2, 1, 0], [1, 2, 0], [3, 3, 0]]), 2)
    b = model.pack([s], [[2 * 96]])
    table = torch.randint(1020, (4, 257))
    table[:, 0] = 0
    table[0, :] = 0
    lang = torch.randn(1, 16, 1920)
    alter = table.clone()
    alter[:, 1:] = 0
    new = dataclasses.replace(b, words=None, view=b.view.clone())
    new.view[0, 0, 0] = 2
    for arm in model.ARMS:
        net = model.Selector(arm).eval()
        x = net(b, table, None if arm == "optical" else lang)
        assert x.isfinite().sum() == 3
        if arm == "joint":
            y = net(b, table, lang, suppress=True)
            assert torch.equal(y, net(new, alter, lang, suppress=True))
        if arm == "lexical":
            assert torch.equal(x, net(new, alter, lang))
        else:
            assert not torch.equal(x, net(new, table, None if arm == "optical" else lang))
        if arm == "optical":
            other = table.clone()
            other[:, 0] = 1
            alt = b.view.clone()
            alt[0, :, 1:] = 35000
            assert torch.equal(x, net(dataclasses.replace(b, words=None, view=alt), other))
        model.objective(x, b.gold).sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
