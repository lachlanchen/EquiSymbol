from types import SimpleNamespace
import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph, png
from equisymbol import article
from equisymbol.document_eye import excerpts as w
from research.article_answers import sources, study as s


class Tokenizer:
    def encode(self, text, **opts):
        return list(map(ord, text))

    def decode(self, ids, **opts):
        return "".join(map(chr, ids))

    def apply_chat_template(self, turns, **opts):
        return "".join(c["text"] for c in turns[0]["content"])


def test_spelling_is_visual():
    proc = SimpleNamespace(tokenizer=Tokenizer())
    x = article.capture("The letter sequence is AB.")
    q = article.capture("What sequence?")
    trial = w.build(proc, [x, x], q)
    words = proc.tokenizer.decode(trial.prompt.ids)
    assert words.endswith(
        "The letter sequence is AB.\n\nThe letter sequence is AB.\n\nQuestion\nWhat sequence?"
    )
    assert trial.info["route"] == "symbols" and not trial.prompt.planes
    # The typed argument is forgotten even if an object has a readable name.
    fake = article.Reading(x.visual, None, None)
    assert w.build(proc, [fake, fake], q) == trial
    assert w.stamp([1, 12]) != w.stamp([11, 2])


def test_fallback():
    tk = Tokenizer()
    q = article.capture("Q")
    black = Glyph.from_image(Image.new("RGB", (5, 7), "black"))
    x = article.capture(Folio((black,)))
    assert w.projection(tk, [x, q]) == (None, "glyph")
    assert w.projection(tk, [article.capture("<|role|>"), q]) == (None, "glyph")
    assert w.projection(tk, [article.capture("L" * 2048)] * 2 + [q]) == (
        None,
        "capacity",
    )
    with pytest.raises(ValueError):
        w.build(None, [], q)
    with pytest.raises(ValueError):
        w.build(None, [x] * 6, q)


def test_montage_input():
    fields = []
    for name, size in [("orange", (300, 63)), ("blue", (120, 45)), ("red", (22, 29))]:
        fields.append(
            article.Reading(
                article.capture("?").visual, png(Image.new("RGB", size, name)), None
            )
        )
    sheet, boxes = w.sheet(fields)
    assert sheet.size == (300, 137 + w.GAP * 2)
    assert boxes[1][:2] == [0, 63 + w.GAP]
    assert sheet.getpixel((165, 63 + w.GAP)) == (255, 255, 255)
    for box, src in zip(boxes, fields, strict=True):
        assert w.pages.identity(sheet.crop(box)) == w.pages.identity(w.image(src))


def test_plan_balances():
    assert [i for k in range(s.CHUNKS) for i in sources.interval(k)] == list(
        range(s.SIZE)
    )
    for column in zip(*(sources.ordering(j) for j in range(len(s.ARMS))), strict=True):
        assert sorted(column) == sorted(s.ARMS)
