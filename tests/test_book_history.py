"""No page labels, crops or protected questions are used in these fixtures."""

from fractions import Fraction
from types import SimpleNamespace as Box
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw
import torch

from equisymbol.document_eye import history as h
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import ink, point_and_read as gaze


def test_bound_preserves_winner_including_unnamed_mass():
    gen = np.random.default_rng(26)
    labels = list("abcdefghi")
    for _ in range(40):
        p = gen.dirichlet([0.4] * len(labels), size=6)
        rows = [
            dict(edition="r", page=i + 1, **h.reduced(labels, dist, 4))
            for i, dist in enumerate(p)
        ]
        q = {"a": 0.625, "d": 0.125, "f": 0.1875}
        directory = h.Directory(iter(rows), len(labels))
        den, _, lo, hi = directory.bounds(q)
        masses = [
            sum(Fraction(record[labels.index(k)]) * Fraction(x) for k, x in q.items())
            for record in p
        ]
        for i, v in enumerate(masses):
            assert Fraction(lo[i], den) <= v <= Fraction(hi[i], den)
        winning = directory.rank(dict(weights=q))
        if winning["answer"]:
            assert winning["answer"]["page"] == masses.index(max(masses)) + 1


def test_rejection_equal_coordinates_not_resolved_by_order():
    seq = [
        dict(edition=k, page=1, probability={"水": 0.66, "木": 0.2}, ceiling=0.14)
        for k in ["a", "b"]
    ]
    d = h.Directory(seq, 3)
    assert d.rank(dict(weights={"水": 0.75}))["status"] == "ambiguous"
    assert d.rank(dict(weights={"水": 0.5}), "a")["status"] == "unclear_question"
    assert d.rank(dict(weights={"水": 0.7}), "a")["answer"]["page"] == 1
    assert d.rank(dict(weights={"木": 0.9}), "a")["status"] == "no_column"
    assert d.rank(dict(weights={"天": 0.9}), "a")["status"] == "no_column"
    assert d.rank(dict(weights={}))["status"] == "unclear_question"
    with pytest.raises(ValueError):
        d.rank(dict(weights={"水": 1.03}))


def test_repeated_location_and_single_long_tail():
    # Two smaller valid probes nominate the same shape. A more likely probe is empty.
    scores = np.zeros((256, 3))
    scores[:, 0] = -100
    scores[:3, 0] = np.log([0.44, 0.30, 0.26])
    strip = Box(focus=lambda x, y: (x, y) if x > 9 else None, frame=None)
    a = Box(read=lambda *x: gaze.shape_names.Reading("山", 1, 0.3, False, 0, 0, 1))
    match = h.propose(strip, a, scores)
    assert match["nominated"] == "山"
    assert match["weights"]["山"] == pytest.approx(0.56)


def test_consecutive_real_streams():
    text = "陶从哪里来？"
    sign = ink.typeset(text)
    packet = h.Carrier.make(h.lexicon(), sign)
    same = [
        text,
        list(vocabulary().encode(text)),
        sign,
        packet.payload,
        h.png(ink.compose(sign)),
    ]
    assert len(set(ink.visual_hash(h.picture(v)) for v in same)) == 1


def test_answer_keeps_unnamed_forms():
    im = Image.new("RGB", (250, 320), "white")
    pen = ImageDraw.Draw(im)
    pen.ellipse((7, 17, 108, 86), outline="black", width=7)
    pen.line((63, 217, 11, 138), fill="black", width=2)
    cells = [
        Box(original=Glyph.from_image(im.crop(box), box=box), strip=None, reading=None)
        for box in ((4, 8, 110, 90), (4, 110, 110, 240))
    ]
    page = Box(items=cells, plane=im, status="ready", turns=0)
    leaf, info = h.observe(Box(read=lambda _: page), im)
    reply = h.export(leaf, info, {}, dict(status="ready"))
    tape = h.Carrier.receive(h.lexicon(), reply.files["history.eqg"])
    assert len(tape.ink) == 2 and tape.ink == h.column(leaf)
    for i, item in enumerate(cells):
        assert (
            Image.open(io.BytesIO(reply.files[f"drawing-{i}.png"])).tobytes()
            == item.original.rgba
        )


def test_gaze_first_pass_and_gradient():
    torch.manual_seed(14)
    net = gaze.Net().eval()
    ft = h.Focus(net).eval()
    sample = torch.randint(256, (2, 32, 2048), dtype=torch.uint8)
    baseline = net(sample)[1]
    score = ft(sample)
    assert torch.equal(score, baseline)
    score.square().mean().backward()
    assert ft.direction.out.weight.grad.norm() > 0


def test_inconsistent_row_rejected():
    with pytest.raises(ValueError):
        h.Directory(
            [dict(edition="a", page=1, probability={"山": 0.59}, ceiling=0.02)], 3
        )
