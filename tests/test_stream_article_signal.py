from types import SimpleNamespace as N
from threading import RLock
import numpy as np
import pytest
from radial.stream_article_signal import Art, Choice, Guided, displayed, WIDTH


def test_count_slots_once_even_if_multiple_witnesses_per_stage():
    def mark(c, stage):
        return dict(c=c, stage=stage)

    x = mark("A", "seal")
    assert displayed(None) is None
    assert displayed(N(head="A", pictures=())) == 0
    assert displayed(N(head="A", pictures=(x, x, mark("B", "bronze"), mark("A", "oracle")))) == 2


def example():
    counts = np.zeros((WIDTH, 3), int)
    counts[0, 1] = 200
    counts[1, 0] = 200
    counts[2, 2] = 200
    return Art(counts)


def test_unit_pseudocount_and_missing_page():
    art = example()
    assert np.allclose(art.likelihood.sum(0), 1.0) and art.likelihood.min() > 0
    first = Choice("picture", (0.6, 0.25, 0.15), "foo")
    assert art.update(first, None) is first
    assert art.update(first, 0).arm == "field"
    assert art.update(first, 2).arm == "illustrated"
    assert art.update(first, 1).arm == "picture"
    second = art.update(first, 0)
    assert second.probabilities[1] == pytest.approx(0.25 * 201 / (0.75 + 0.25 * 201))
    for index in (True, -1, 7, 2.0):
        with pytest.raises(ValueError):
            art.update(first, index)
    with pytest.raises(ValueError):
        art.update(Choice("field", (0.6, 0.25, 0.15), "wrong"), 1)
    tied = Choice("picture", (0.5, 0.5, 0.0), "tied")
    assert art.update(tied, 3).arm == "picture"


def test_one_lookup_and_one_answer_even_with_change():
    calls = []
    page = N(head="A", pictures=())
    query = N(query=N(folio="ink"))

    def lookup(q):
        assert q is query
        calls.append("lookup")
        return N(page=page)

    def reply(q, visit, *, edit, notify):
        assert q is query and visit.page is page and edit == "preserve"
        calls.append("reply")
        return N(answer="original", items=(), edited=True)

    original = Choice("picture", (0.6, 0.25, 0.15), "ink")
    shared = N(
        agent=N(guard=RLock()),
        choose=lambda _: (original, N(consult=lookup)),
        members={"field": N(write=reply)},
    )
    answer = Guided(shared, example()).answer(query, edit="preserve")
    assert answer.initial is original and answer.choice.arm == "field"
    assert answer.visit.page is page and answer.answer == "original" and answer.edited
    assert calls == ["lookup", "reply"]
