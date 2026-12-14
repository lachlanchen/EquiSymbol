"""Test the public typed, saved and unencoded image interface."""

from types import SimpleNamespace
from PIL import Image
import pytest
from radial.stream_selection_base import lexicon
from radial.stream_folio import Glyph, Folio
from radial.stream_exchange import dumps, loads
from radial.stream_ink_sheet import sheet, unpack
from radial.read_glyphs import direct, run, save, describe


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def stamp(color):
    return Glyph.from_image(Image.new("RGBA", (13, 17), color), text="错", suggested="x")


def test_mixed_unknowns(joint):
    letters = joint.alphabet.spelling.render(b"me")
    a = stamp((1, 4, 3, 0))
    b = stamp((0, 4, 3, 0))
    original = Folio((letters.cells[0], a, b, a, letters.cells[1]))
    frames = list(original.pages())
    html = sheet(original)
    for config in (dict(frames=frames), dict(stream=html), dict(stream=dumps(joint.encode(original)))):
        inp = direct(joint, **config)
        assert inp.original == original.strip_labels()
        assert inp.visible.letters == ("m", None, None, None, "e")
        assert inp.visible.named(joint).strip_labels() == original.strip_labels()
        files = {}
        d = describe(joint, inp, "test", files, True)
        assert "projection" not in d and len(files) == 2
        assert unpack(files["test-visible.html"]) == original.strip_labels()


def test_canonical_unlisted(joint):
    q = "水𠮷𒀀AΑА\U0010ffff\ufffc"
    r = direct(joint, text=q)
    assert r.visible.projected == q
    assert not r.visible.record()["pictures"]
    assert direct(joint, stream=sheet(r.original)).visible.letters == tuple(q)


def test_original_answer(joint):
    a = Folio(tuple(stamp((i, 0, 0, i)) for i in range(37)))
    files = {}
    save(joint, files, "answer", a, False)
    for v in (
        unpack(files["answer.html"]),
        joint.read(loads(files["answer.eqg"], joint)).cells,
        Folio.join([files["answer-000.png"]]),
    ):
        assert v.strip_labels() == a.strip_labels()


@pytest.mark.parametrize(
    "opts",
    [{}, {"text": ""}, {"text": "a", "stream": b"123"}, {"frames": []}, {"stream": b"<svg></svg>"}],
)
def test_rejects_invalid_or_multiple_inputs(joint, opts):
    with pytest.raises(ValueError):
        direct(joint, **opts)


def test_picture_only_export():
    r, files = run(SimpleNamespace(outlines=False, pictures_only=True, text="新作", task="read"))
    assert not any(p.endswith(".eqg") for p in files)
    assert "text" not in r["answer"] and "projection" not in r["source"]
    assert r["answer"]["cells"] == 2 and r["source"]["original"] == r["answer"]["visual"]


def test_complete_selection_record_keeps_one_original_stop(monkeypatch, joint):
    from radial import stream_quote_evidence
    from radial.stream_passage_pointer import Reader
    from radial.stream_visual_answer import output
    from radial.stream_quote_page import restore
    from radial.stream_image_pointer import INTERVAL
    from radial.read_glyphs import select

    def traced(engine, q, p):
        mark = output(joint, p.cells, INTERVAL, 0.7, 0.2, "complete")
        return restore(joint, q, p, mark, ("a", "xyz"), 1), dict(confidence=0.7)

    monkeypatch.setattr(Reader, "load", lambda *args, **kwargs: None)
    monkeypatch.setattr(stream_quote_evidence, "read", traced)
    source = direct(joint, text="xyz")
    reply, _, record = select(joint, source, direct(joint, text="a"), "complete", "cpu")
    assert record["stop"] == "edge" and record["visible_positions"] == (1,)
    assert (
        record["estimates"]["answer"] == "y"
        and reply.strip_labels() == source.visible.visual.take([1]).strip_labels()
    )
