from types import SimpleNamespace
from threading import RLock
from PIL import Image
import pytest

from radial.stream_subject import Subject, decode, identified, record
from radial.stream_visual_answer import output
from radial.stream_folio import Folio, Glyph
from radial.stream_selection_base import lexicon
from radial.stream_selection_input import INTERVAL


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def test_extract(joint):
    q = identified(joint, "How did the character 林 evolve?")
    slot = q.project().index("林")
    candidate = record(output(joint, q, slot * INTERVAL, 0.8, 0.1, "lexical"))
    assert decode(joint, q, candidate).project() == "林"
    for k, v in dict(
        left=slot + 1,
        probability=0.01,
        source="0" * 64,
        projection="森",
        surface="a" * 64,
        arm="optical",
        code="",
    ).items():
        with pytest.raises(ValueError):
            decode(joint, q, dict(candidate, **{k: v}))
    with pytest.raises(ValueError):
        decode(joint, identified(joint, "How did the character 森 evolve?"), candidate)


def test_anonymous_input_does_not_pass(joint):
    ink = Glyph.from_image(Image.new("RGBA", (21, 20), "black"), text="木")
    with pytest.raises(ValueError):
        identified(joint, Folio((ink,)))
    with pytest.raises(ValueError):
        identified(joint, " ")


@pytest.mark.parametrize("term", ["𠮷", "water", "夫"])
def test_one_call_no_retry(joint, term):
    text = "Look at " + term + " here"

    class Fake:
        arm = "lexical"

        def select(self, value, page):
            assert page is None
            return output(joint, value, 8 * INTERVAL + len(term) - 1, 0.4, 0.3, self.arm)

    f = Fake()
    f.joint = joint
    lookups = []
    agent = SimpleNamespace(
        guard=RLock(), model=SimpleNamespace(shelf=SimpleNamespace(lookup=lookups.append))
    )
    camera = SimpleNamespace(
        query=SimpleNamespace(view=SimpleNamespace(text=text)), history=(), question=None
    )
    x = Subject(f).visit(agent, camera)
    assert lookups == [term] and x.page is None and x.literal == term
    assert x.title.trace()["selection"]["projection"] == term
