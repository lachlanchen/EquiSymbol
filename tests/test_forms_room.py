from dataclasses import replace
from types import SimpleNamespace
import pytest
from PIL import Image, ImageDraw

from equisymbol import form_ink, form_reader
from equisymbol.document_eye import forms
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import Pieces, lexicon, vocabulary
from radial.stream_folio import Folio, png


def fixture():
    paper = Image.new("RGB", (167, 83), "white")
    marks = ImageDraw.Draw(paper)
    marks.rectangle((3, 11, 62, 24), "gray")
    marks.line([(73, 22), (78, 13), (83, 18), (91, 17)], "blue", width=3)
    field = (71, 9, 95, 26)
    sheet = SimpleNamespace(source=paper, rectangles=[(1, 8, 66, 27), field])
    answer = form_reader.Reply(
        form_ink.quote(paper, field), field, 1, 0.79, (), 0, 0.8, None, None
    )
    return sheet, answer


def test_anonymous_mark_round_trip():
    sheet, answer = fixture()
    request = forms.render("Name")
    result = forms.show(sheet, request, answer)
    payload = result.files["answer.eqg"]
    received = Carrier.receive(lexicon(), payload)
    assert received.characters == (None,)
    assert received.ink == answer.original.strip_labels()
    assert result.files["answer.png"] == png(
        sheet.source.crop(answer.position).convert("RGBA")
    )
    assert (
        forms.render(payload).tobytes() == sheet.source.crop(answer.position).tobytes()
    )
    assert result.record["selected"] == list(answer.position)
    with pytest.raises(ArithmeticError):
        forms.show(sheet, request, replace(answer, position=(10, 8, 36, 24)))


def test_empty_is_not_an_answer():
    sheet, answer = fixture()
    empty = replace(answer, original=Folio(()), position=None, address=None, key=None)
    result = forms.show(sheet, forms.render("Italien"), empty)
    assert result.record["stop"] == "empty"
    assert result.record["selected"] is None
    assert not {"answer.png", "answer.eqg", "label.png"}.intersection(result.files)


def test_one_print_for_every_entry():
    name = "Name"
    same = forms.render(name)
    ids = [vocabulary().vocabulary.index(bytes([b])) for b in name.encode()]
    formats = [ids, Pieces.external([b"Na", b"me"]), same, png(same)]
    for value in formats:
        assert forms.render(value).tobytes() == same.tobytes()
    assert forms.render("年月日").width > 60
    with pytest.raises(ValueError):
        forms.render("\U0010ffff")
    with pytest.raises(ValueError):
        forms.render([True])
