from base64 import b64encode
from types import SimpleNamespace as N
from threading import RLock

from PIL import Image
import pytest

from radial.stream_exchange import dumps
from radial.stream_folio import Folio, Glyph
from radial.stream_selection_base import lexicon
from radial.stream_subject import Subject
from radial.stream_subject_desk import checked, VERIFY, Drawings, Reader
from radial.stream_quotation_choice import share, serve
from radial.stream_visual_answer import output


@pytest.fixture(scope="module")
def codec():
    return lexicon()[1]


def bank(a=0, b=1):
    return Folio(tuple(Glyph.from_image(Image.new("RGBA", (12, 7), (v, 8, 35, 255))) for v in (a, b)))


def test_no_sign_inference_or_visible_fallback():
    desk = N(
        agent=object(),
        writers=dict(reference=object()),
        optical_decoders={"reference": None},
        choices={},
        signs=N(readers={"reference": 0}),
        signature="test",
    )
    alias = share(desk, N(agent=desk.agent), "digest", name="subject", typed=True)
    desk.choices["subject"] = alias
    assert alias.signs is None and not alias.optical_decoders
    assert desk.signs is not None and desk.optical_decoders and alias.signature != desk.signature
    with pytest.raises(ValueError, match="standard decoding"):
        serve(desk, dict(author="subject", op="generate", route="reference", visible="path"), None)
    checked(VERIFY)
    with pytest.raises(ValueError):
        checked("0" * 64)


def test_drawing_input_is_an_addressed_edition(codec):
    old = bank()
    edits = bank(0, 16)
    agent = N(joint=codec)

    def saved(f):
        return dict(original=old.fingerprint, eqg=b64encode(dumps(codec.encode(f))).decode())

    r = Drawings.parse(agent, saved(edits))
    assert r.changed(old) == (1,)
    assert Drawings.parse(agent, saved(bank(1, 0))).changed(old) == (0, 1)
    for wrong in (old, old.take([1])):
        with pytest.raises(ValueError):
            Drawings.parse(agent, saved(wrong)).changed(old)
    with pytest.raises(ValueError):
        r.changed(bank(0, 12))
    with pytest.raises(ValueError):
        Drawings.parse(agent, saved(codec.alphabet.spelling.render(b"AB")))
    with pytest.raises(ValueError):
        Drawings.parse(agent, {**saved(edits), "labels": "AB"})


def test_visible_request_drives_one_lookup(codec):
    class Select:
        arm = "lexical"
        joint = codec

        def select(self, value, page):
            assert page is None
            return output(codec, value, 0, 0.8, 0.1, "lexical")

    calls = []

    def use(q, visit, **kwargs):
        assert visit.page is None
        assert kwargs["edit"] is None
        return N(answer=N(positions=()), items=())

    writer = N(
        agent=N(model=N(shelf=N(lookup=calls.append)), guard=RLock()),
        joint=codec,
        arm="early",
        write=use,
    )
    model = Reader(Subject(Select()), writer)
    text = "林是怎么写的"
    q = N(
        query=N(view=N(text=text), folio=codec.alphabet.spelling.render(text.encode())),
        history=(),
        question=None,
    )
    answer = model.answer(q)
    assert not answer.drawings and calls == ["林"]
    q.query.view.text = "森"
    with pytest.raises(ValueError):
        model.answer(q)
    assert calls == ["林"]
