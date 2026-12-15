"""Signed-byte precision, tie handling and exact visual addresses."""

import torch
import pytest
from PIL import Image, ImageDraw

from radial.ilm.language import Input, Folio, Glyph
from radial.ilm.alphabet import Gate
from radial.ilm.scaled_alphabet import ScaledAlphabet, encode_vectors, search, products
from radial.ilm.mark_encoder import Encoder


def tape(*marks):
    cells = []
    for j in marks:
        img = Image.new("L", (28, 28), 255)
        if j:
            p = ImageDraw.Draw(img)
            p.rectangle((1, 1, 4, 24), fill=0)
            p.rectangle((1, 4 * j, 23, 4 * j + 2), fill=0)
        cells.append(Glyph.from_image(img))
    return Input().stream(Folio(tuple(cells)))


@pytest.mark.parametrize("mode,each", [("scaled", 133), ("float16", 257)])
def test_provenance_masks_and_ties(mode, each):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(271)
        net = Encoder().eval()
    keys = tape(2, 0, 3, 2, 1)
    views = tape(0, 0, 5, 2, 6)
    idx = ScaledAlphabet(net, keys, views, precision=mode)
    assert idx.index_bytes == each * 8
    x = tape(2, 0, 5)
    r = idx.align(x, chunk=1)
    assert r == idx.align(x, chunk=3)
    assert r.hits[0].position == 0 and r.hits[0].other == 3
    assert r.hits[0].gap == 0 and r.hits[0].view == 0 and r.hits[1] is None
    assert not Gate(-1, 0).accepts(r.hits[0])
    assert r.hits[2].position == 2 and r.hits[2].view == 1
    assert r.candidate(2, witness=True).copy.apply(views).visual.cells == views.cells[2:3]
    assert r.candidate(2).copy.apply(keys).visual.cells == keys.cells[2:3]
    assert r.original(2).copy.apply(x).visual.cells == x.cells[2:3]
    with torch.no_grad():
        next(net.parameters()).zero_()
    with pytest.raises(ValueError):
        idx.align(x)


def test_scale_affects_score_and_ranking():
    v = torch.zeros(3, 128)
    v[0, 0] = 0.875
    v[1, 0] = 0.125
    k = encode_vectors(v[None], "scaled")
    q = encode_vectors(v[1:], "scaled")
    a, b = search(q, k, torch.ones(1, 3, dtype=torch.bool), [7, 12, 22], 2)
    assert a.position == 7 and a.score == 0.875 * 0.125 and a.runner_up == 0.125**2
    assert b.position == 7 and b.gap == 0 and b.score == 0
    zero, scales = q
    assert scales[-1] == 1 and not zero[-1].any()


def test_largest_integer_and_rounding():
    v = torch.full((2, 128), 127, dtype=torch.int8)
    v[1, :].neg_()
    dots = products(v, v[None], torch.ones(1, 2))
    assert dots.tolist() == [[[2064512, -2064512], [-2064512, 2064512]]]
    x = torch.tensor([[0.5, 1.5, 2.5, -1.5, 127.0, -127.0] + [0.0] * 122])
    assert encode_vectors(x, "scaled")[0][0, :6].tolist() == [0, 2, 2, -2, 127, -127]
    for bad in (torch.full((1, 128), torch.nan), torch.zeros(2, 6), v):
        with pytest.raises(ValueError):
            encode_vectors(bad, "scaled")


def test_single_candidate_and_rejected_precision():
    keys = tape(1)
    net = Encoder().eval()
    item = ScaledAlphabet(net, keys).align(keys).hits[0]
    assert item.other is None and item.runner_up is None and item.gap == float("inf")
    with pytest.raises(ValueError):
        ScaledAlphabet(net, keys, precision="byte")


def test_all_products_against_explicit_integers():
    from research.verify_ilm_scale import independent

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73506)
        q = torch.randn(26, 128)
        k = torch.randn(53, 128)
        q[0].zero_()
        k[7].zero_()
    expected, s = independent(q.numpy(), k.numpy())
    base, _ = encode_vectors(q, "scaled")
    gallery, t = encode_vectors(k[None], "scaled")
    assert s[0] == 1
    assert torch.equal(products(base, gallery, t)[0], torch.from_numpy(expected))


def test_registered_gate_is_inclusive():
    from research.scale_ilm_alphabet import summarize

    src = dict(position=1, other=0, score=0.7)
    alt = dict(position=0, other=1, score=0.6)
    before = [dict(gold=1, full=src) for _ in range(100)]
    assert summarize([src] * 99 + [alt], before)["qualified"]
    assert not summarize([src] * 98 + [alt] * 2, before)["qualified"]
