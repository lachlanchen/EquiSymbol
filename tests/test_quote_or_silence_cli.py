import json
from argparse import ArgumentParser
from hashlib import sha256
from PIL import Image
import pytest
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import Pieces, lexicon
from equisymbol import read_quote as app
from equisymbol.uncertain_page import Reply
from equisymbol.reading_session import _Fixed


def aligned(known=True):
    a = lexicon().alphabet.spelling.cell("A").anonymous()
    original = Glyph.from_image(Image.new("RGB", (19, 24), (227, 18, 19)))
    field = _Fixed(
        Folio((a, original)),
        Folio((a, a if known else original)),
        ((5, 10, 17, 23), (17, 11, 36, 35)),
    )
    return Reply(
        field.stream(1, 2), field.stream(1, 2, proposed=True), 1, 2, 0.73, field
    )


def test_preserve_original_and_spell(tmp_path):
    out = tmp_path / "answer"
    r = aligned()
    data, files = app.prepare(r)
    app.save(out, data, files)
    actual = json.loads((out / "result.json").read_bytes())
    assert actual["text"] == "A" and actual["interval"] == [1, 2]
    assert actual["boxes"] == [[17, 11, 36, 35]]
    assert actual["streams"]["answer"]["ids"] is None
    assert Pieces.native(actual["streams"]["spelling"]["ids"]).text == "A"
    assert actual["streams"]["page"]["size"] == 2
    for name, digest in actual["files"].items():
        assert sha256((out / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        app.save(out, data, files)
    parser = ArgumentParser()
    app.argument(parser, "", "PAGE")
    app.argument(parser, "question-", "QUESTION")
    a = parser.parse_args(
        [
            "--glyphs",
            str(out / "answer.eqg"),
            "--question-tokens",
            json.dumps(actual["streams"]["spelling"]["ids"]),
        ]
    )
    assert app.value(a, "") == r.evidence and app.value(a, "question-").text == "A"


def test_unnamed_is_not_an_abstention():
    r = aligned(False)
    data, files = app.prepare(r, app.s.Verdict(r, True, 0.0, 0.0))
    assert data["status"] == "released" and data["text"] is None
    assert data["unreadable"] == [0]
    assert files["answer.eqg"] == files["spelling.eqg"]


def test_refusal_has_no_answer():
    r = aligned()
    v = app.s.Verdict(r, False, -1.0, 0.0)
    data, files = app.prepare(r, v)
    assert v.answer is None and data["status"] == "withheld"
    assert all(data[key] is None for key in ("interval", "text", "boxes", "unreadable"))
    assert set(files) == {"page.eqg", "page.png", "working.eqg", "working.png"}


def test_require_cutoff_digest(tmp_path):
    with pytest.raises(SystemExit):
        app.main(
            [
                "--image",
                "photo.jpg",
                "--question-text",
                "Where?",
                "--out",
                str(tmp_path / "notcreated"),
                "--check",
                "unverified.json",
            ]
        )
    with pytest.raises(ValueError):
        _Fixed(Folio(()), Folio(()))
