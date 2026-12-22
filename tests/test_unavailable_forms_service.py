"""Tests for exact display, refusal and first-occurrence bookkeeping."""

from dataclasses import replace
from types import SimpleNamespace
from PIL import Image
import pytest

from equisymbol import ask_form as api
from equisymbol.visual_dialogue import ink, visual_quotation as q, volume
from research.unavailable_forms import service


def instance():
    source = {
        "page": "https://commons.wikimedia.org/wiki/File:synthetic_fixture",
        "license": "example",
    }
    rows = (
        volume.Slot(
            "seal",
            "Seal <script>",
            q.Glyph.from_image(Image.new("RGB", (15, 13), "navy")),
            (source,),
        ),
    )
    table = volume.Table("word", rows)
    sheet = q.Sheet.print(table)
    choice = q.address([1])
    record = q.Answer(
        q.visual_subject.Opening("word", "letters", (), (), ()),
        sheet,
        choice,
        rows[0].ink,
    )

    class Network:
        selector = None

        def answer(self, library, image):
            return record

    def check(keep):
        return SimpleNamespace(
            inspect=lambda *args: api.policy.Check(
                ("x",),
                ("y",),
                (0 if keep else 3,),
                api.policy.compare([1], [0 if keep else 3]),
                "available",
            )
        )

    reader = api.Reader(Network(), lambda name: table, check(True))
    return reader, replace(reader, inventory=check(False))


def test_article(tmp_path):
    reader, denied = instance()
    for policy, model in (("strongest", reader), ("pooled", denied), ("raw", denied)):
        out = model.read("A word", policy)
        out.write(tmp_path / policy)
        report = service.generated(tmp_path / policy)
        visible = report["status"] == "quoted"
        assert ("answer.eqg" in report["files"]) == visible == (policy != "pooled")
        assert (report["box"] is not None) == visible
        body = (tmp_path / policy / "index.html").read_text()
        assert "<script>" not in body and "&lt;script&gt;" in body
        assert ('download="answer.eqg"' in body) == visible
        assert (
            ink.visual_hash(ink.photo(out.files["question.png"])) == report["request"]
        )
        with pytest.raises(ValueError):
            out.write(tmp_path / policy)


def test_cases():
    data = dict(
        sent=dict(strongest=False, pooled=False),
        decisions=dict(strongest="declined"),
        available=True,
        opened=True,
        correct=dict(strongest=False, raw=True),
    )
    assert "lost" in service.specimen(data)
    assert "declined" not in service.specimen(data)
    assert "declined" in service.specimen(
        dict(data, correct=dict(strongest=True, raw=False), available=False)
    )
