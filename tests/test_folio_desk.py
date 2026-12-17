"""End-to-end page exchange on disposable weights. All replies are neural decisions."""

from base64 import b64decode
import orjson
from PIL import Image, ImageDraw, ImageFont
import pytest

from radial.ilm.tokens import vocabulary
from radial.stream_folio_desk import previous, read, inspect
from radial.stream_library_desk import png, encode, unpack
from equisymbol.reading_session import Session

pytest_plugins = ("test_visual_language",)


def send(system, source, questions, **options):
    value = read(
        previous.VisualWorkbench(system), dict(op="folio", source=source, questions=questions, **options)
    )
    return orjson.loads(orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY))


def unpacked(view):
    stream = unpack(b64decode(view["file"]))
    assert stream.fingerprint == view["fingerprint"]
    return stream


def test_multi_question_image(system, monkeypatch):
    im = Image.new("L", (728, 71), 255)
    ImageDraw.Draw(im).text(
        (10, 8), "Rail tickets cost 31 dollars.", font=ImageFont.truetype("DejaVuSans.ttf", 36), fill=0
    )
    source = dict(image=encode(png(im)))
    qs = ["How much?", "What does a ticket cost?", "How much?"]
    actual = Session(system).open(im.convert("RGBA"))
    control = [actual.ask(q) for q in qs]
    seen = []
    run = Session.open

    def trace(model, *args):
        seen.append(len(args))
        return run(model, *args)

    monkeypatch.setattr(Session, "open", trace)
    result = send(system, source, [dict(text=q) for q in qs])
    assert seen == [1]
    assert len(result["boxes"]) > 6
    physical = unpacked(result["original"])
    assert unpacked(result["working"]) == actual.glyphs()
    for i, box in enumerate(result["boxes"]):
        assert physical.cells[i].original() == im.crop(box).convert("RGBA")
    for row, truth in zip(result["rows"], control, strict=True):
        reply = truth.answer
        assert row["start"] == reply.left and row["end"] == reply.right
        assert row["score"] == pytest.approx(truth.score, abs=2e-5)
        assert row["letters"] == list(reply.spelling().cells)
        assert unpacked(row["selected"]) == reply.visual
        assert unpacked(row["observed"]) == reply.evidence


def test_preserve_output_before_and_after_edit(system):
    text = "The seal was red."
    question = [dict(text="What color?")]
    raw = send(system, dict(text=text), question)
    coded = send(system, dict(tokens=list(vocabulary().encode(text))), question)
    assert unpacked(coded["working"]) == unpacked(raw["working"])
    source = dict(ink=raw["original"]["file"])
    new = Image.frombytes("RGBA", (4, 3), bytes(range(48)))
    edits = [dict(at=1, put=dict(mark=encode(png(new)))), dict(at=5, put=dict(text="雨"))]
    auth = {"from": raw["original"]["fingerprint"], "edits": edits}
    after = send(system, source, question, anonymous=True, **auth)
    assert after["changes"] == [1, 5]
    assert after["boxes"] is None
    assert unpacked(after["original"]) == unpacked(raw["original"])
    assert unpacked(after["working"]).cells[1].original() == new
    assert "letters" not in after["working"] and "letters" not in after["rows"][0]
    other = send(system, source, question, **auth)
    assert other["working"]["letters"][1] is None
    assert other["working"]["tokens"] is None
    assert other["rows"][0]["observed"] == after["rows"][0]["observed"]
    with pytest.raises(ValueError):
        send(system, dict(text="The seal was gray."), question, **auth)
    with pytest.raises(ValueError):
        send(system, source, question, **{**auth, "edits": edits + edits})


@pytest.mark.parametrize(
    "kwargs",
    [{"questions": []}, {"questions": [1] * 9}, {"anonymous": "yes"}, {"edits": [1]}, {"mode": "other"}],
)
def test_reject_malformed(kwargs):
    with pytest.raises(ValueError):
        inspect({"op": "folio", "questions": [{"text": "Where?"}], **kwargs})
