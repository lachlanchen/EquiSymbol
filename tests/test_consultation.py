"""Closed artificial questions. No trained model or commercial book required."""

from types import SimpleNamespace
from research.consultation import choose as s
from equisymbol.visual_dialogue import volume as v
from radial.stream_folio import Glyph


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def one(value, designation, alias=False):
    mark = Glyph.from_image(v.strip(value))
    link = dict(field=designation, source="fixture")
    return v.Slot(
        designation, designation, mark, (link, link) if alias else (link,), value
    )


def example(y="to grow", alias=False):
    page = SimpleNamespace(head="growth", group="one")
    rows = (one("grow", "base"), one(y, "parts", alias))
    return s.eligible(
        page, v.Table(page.head, rows), "word", "composition", 1, "example", Tokenizer()
    )


def test_answer_overlap():
    assert example() == "answer overlap"
    assert example("verb", True) == "no pair on sheet"
    assert example("x" * 41) == "answer length or encoding"
    assert example("verb") == "answer in prompt"


def test_question_family():
    page = SimpleNamespace(head="useless", group="two")
    left = one("use", "base")
    right = one("less", "suffix")
    assert (
        s.eligible(
            page,
            v.Table(page.head, (left, right)),
            "word",
            "composition",
            0,
            "different",
            Tokenizer(),
        )
        == "answer in prompt"
    )
    page = SimpleNamespace(head="rationality", group="three")
    rows = (one("Latin", "source language"), one("ratio-nale", "source form"))
    row, answers = s.eligible(
        page, v.Table(page.head, rows), "word", "borrowing", 0, "example", Tokenizer()
    )
    assert [q["language"] for q in row["questions"]] == ["en", "zh"]
    assert [t["text"] for t in answers["answers"]] == ["Latin", "ratio-nale"]
    assert "Latin" not in str(row) and "ratio-nale" not in str(row)
    assert all(s.photograph(q).mode == "RGB" for q in row["questions"])
