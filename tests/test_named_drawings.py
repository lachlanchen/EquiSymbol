from dataclasses import replace
from itertools import product
from collections import Counter
import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import ink, named_drawings as m, volume
from radial.stream_folio import Glyph
from research.named_drawings import study as s, train, prepare
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon


def test_all_short_paths_and_omissions():
    a = np.random.default_rng(800)
    for k in range(2, 5):
        for n in range(1, 7):
            p = a.dirichlet(np.ones(k), size=n)
            direct = Counter()
            for raw in product(range(k), repeat=n):
                seq = m.greedy(np.eye(k)[list(raw)])
                direct[seq] += np.prod(p[range(n), raw])
            got = m.paths(p)
            assert 1 - sum(got.values()) == pytest.approx(
                sum(value for key, value in direct.items() if key not in got), abs=1e-12
            )
            for key, value in got.items():
                assert value == pytest.approx(direct[key], abs=1e-13)
    p = np.array([[0.6, 0.4], [0.6, 0.4]])
    assert m.greedy(p) == () and m.paths(p)[1,] == pytest.approx(0.64)
    assert sum(m.paths([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]).values()) == 0.0
    with pytest.raises(ValueError):
        m.paths([[1.0, 1.0]])


def test_cell_order_and_reject():
    a = s.alphabet()
    g = [
        Glyph.from_image(Image.new("RGB", (128, 128), (i, 40, 0)))
        for i in (10, 120, 200)
    ]
    tab = volume.Table(
        "ABC",
        tuple(volume.Slot(k, volume.STAGES[k], v, ()) for k, v in zip(list(a)[:3], g)),
    )
    sel = m.Sequence((list(a.values())[2], list(a.values())[0]), 0.65, 0.07, True)
    pg, boxes = tab.render()
    status, taken, marked = sel.read(pg, boxes)
    assert status == "complete" and taken == (3, 1) and marked == (g[2], g[0])
    assert sel.read(*tab.rotated().render())[2] == marked
    buf, _ = tab.transmit(marked)
    assert Carrier.receive(lexicon(), buf.payload).ink.cells == marked
    assert sel.read(*tab.render(labels=False)) == ("unavailable", (), ())
    assert not replace(sel, confident=False).read(pg, boxes)[2]
    assert not replace(sel, captions=sel.captions[:1] * 2).read(pg, boxes)[2]
    dupe = volume.Table(
        "ABC", tab.rows[:2] + (replace(tab.rows[2], label=tab.rows[0].label),)
    )
    assert (
        replace(sel, captions=sel.captions[1:]).read(*dupe.render())[0] == "unavailable"
    )


def test_optical_strip_gradient_and_blank():
    import random

    torch.manual_seed(132)
    imgs = []
    for lang in ("zh", "en"):
        for n in (0, 2):
            q = prepare.training(
                random.Random(n), lang, "水", list(prepare.TERMS[lang])[:n]
            )
            im = ink.compose(ink.typeset(q), width=340)
            imgs.append(m.strip(ink.snapshot(prepare.photo_to_bytes(im), damage=5)))
    assert min(x.max() for x in imgs) > 100
    net = m.Net()
    seq = net(torch.from_numpy(np.stack(imgs)))
    assert seq.shape == (4, m.WIDTH // 8, 7)
    assert torch.allclose(
        torch.cdist(net.code, net.code)[~torch.eye(7, dtype=torch.bool)],
        torch.full((42,), (7 / 3) ** 0.5),
    )
    loss = train.batch_loss(seq, torch.tensor([[0, 0, 0], [3, 5, 0]] * 2))
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())
    assert m.strip(Image.new("L", (120, 100), 255)).sum() == 0


def test_compare_lattices_and_true_copy(tmp_path):
    from research.named_drawings import audit
    from equisymbol import language
    from equisymbol.named_forms import Quotes

    rng = np.random.default_rng(4829)
    for n in (1, 5, 15, 208):
        p = rng.dirichlet(np.ones(7), size=n)
        states = m.paths(p)
        a, b, c = audit.lattice(p)
        assert a == max(states, key=states.get)
        assert b == pytest.approx(states[a], rel=1e-10)
        assert 1 - c == pytest.approx(sum(states.values()), abs=1e-12)
    caption = s.alphabet()
    names = (caption["oracle"], caption["bronze"])

    class Source:
        def recognize(self, photo):
            return (m.Sequence(names, 0.76, 0.06, True), None)

    shelf = Quotes(reader=Source())
    reply = shelf.ask("甲骨文、金文", heading="馬")
    assert reply.stop == "complete" and reply.ids is None
    reply.save(tmp_path / "seen")
    assert language.see(tmp_path / "seen" / "answer.eqg").glyphs == reply.glyphs
    assert [g.digest for g in reply.glyphs.cells] == audit.expected(
        shelf.book.entries["馬"], ["oracle", "bronze"], shelf.book
    )
    assert shelf.ask("甲骨文、金文", heading="unknown").eqg is None
    with pytest.raises(ValueError):
        shelf.ask("甲骨文、金文")
