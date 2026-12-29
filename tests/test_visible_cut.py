"""Integrity of the page-to-carrier interface, using a small optical fixture."""

from types import SimpleNamespace as Object
from io import BytesIO

from PIL import Image
import pytest
import torch

from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import Folio, Glyph
from equisymbol.document_eye import highlight as h
from equisymbol.visual_dialogue import reading, print_run
from equisymbol.visible_reply import Carrier
from research.visible_cut.grade import decide, difference
from research.visible_cut.study import FORMS


class Eye:
    def __call__(self, frame):
        k = frame[:, 0, ::4].float() / 255
        return None, torch.stack((k, 1 - k), -1)

    def read(self, v):
        return v


def fixture():
    net = Object(
        training=False,
        optical=Object(eye=Eye()),
        language=Object(directions=torch.eye(2), marker=torch.full((4, 2), -1.0)),
    )
    net.language.passage = lambda x, q: (1, 2, 4.0)
    return h.Reader(Object(adaptive=net, stamp={}, reader=Object(model=net)))


def test_centre_per_mark_and_empty_address():
    p = Image.new("L", (32, 32), 255)
    p.putpixel((16, 0), 0)
    on = Glyph.from_image(p)
    blank = Glyph.from_image(Image.new("L", (32, 32), 255))
    body = Folio((on, blank) * 65)
    y = h.project(fixture().model, body)
    assert y.shape == (130, 2)
    assert torch.all(y[::2] == torch.tensor([1.0, 0.0])) and torch.all(y[1::2] == -1)


def test_unencoded_cropped_marks_keep_hidden_colour_and_size():
    first = Glyph.from_image(Image.new("RGB", (8, 8), "red"))
    original = Image.new("RGBA", (9, 32), (15, 17, 11, 0))
    original.putpixel((2, 2), (55, 11, 45, 127))
    g = Glyph.from_image(original)
    raw = Carrier.make(lexicon(), Folio((first, g))).payload
    reply = fixture()(raw, "什么？")
    assert reply.record["copy"] is None
    assert reading.opaque(reply.files["answer.eqg"]).cells == (g,)
    page = Image.open(BytesIO(reply.files["source.png"]))
    assert print_run.recover(page, reply.record["boxes"]).cells == (g,)
    assert reply.record["location"]["answer"] == (1, 2)


def test_piece_and_strip_identity():
    f = fixture()
    text = "河中的鱼"
    a = f(text, "鱼在哪？")
    b = f(list(vocabulary().encode(text)), list(vocabulary().encode("鱼在哪？")))
    c = f(a.files["source.eqg"], a.files["question.eqg"])
    assert a.files == b.files == c.files
    assert a.record["copy"] == b.record["copy"] == "中"
    assert c.record["copy"] is None


def test_no_guess_without_visible_input():
    f = fixture()
    with pytest.raises(ValueError):
        f(" ", "一个问题")
    with pytest.raises(ValueError):
        f(b"%PDF-", "问题")
    with pytest.raises(ValueError):
        f("一二三", "一" * 129)
    with pytest.raises(ValueError):
        f("一二三", None)


def test_wrong_endpoint_and_wrong_text_refused():
    f = fixture()
    source = h.field(f.model, "一二三")
    for d in ((2, 1, 1.0), (-1, 2, 3.0), (0, 3, float("nan")), (0, 4, 1.0)):
        with pytest.raises(ArithmeticError):
            h.emit({}, source, source, d)
    from dataclasses import replace

    with pytest.raises(ArithmeticError):
        h.emit({}, replace(source, spelling="一四三"), source, (1, 2, 2.0))


def test_one_language_body():
    f = fixture()
    f.desk.reader.model = Object(optical=f.model.optical, language=Object())
    with pytest.raises(ValueError):
        h.Reader(f.desk)


def test_article_pairs_do_not_double_count_one_hit():
    import numpy as np

    one = [dict(article=i // 2, question=i, hit=int(i % 2 == 0)) for i in range(192)]
    current = [dict(v, hit=1) for v in one]
    pick = np.zeros((10, 96), dtype=int)
    assert difference(current, one, pick)["delta"] == 1.0
    ok = {k: dict(hit_pairs=45, complete=192) for k in FORMS}
    diffs = {k: dict(pairs=20, earlier=22) for k in FORMS}
    counts = {k: 192 for k in FORMS}
    assert all(decide(192, counts, ok, diffs).values())
    diffs["jpeg"]["pairs"] -= 1
    assert not decide(192, counts, ok, diffs)["pictures"]
