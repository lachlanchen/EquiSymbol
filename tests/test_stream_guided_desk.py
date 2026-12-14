from types import SimpleNamespace as N
from threading import RLock

import numpy as np
import pytest
from radial.stream_guided_desk import Reader, Choice, verify, CHECK
from radial.stream_article_signal import Art, WIDTH
from radial.stream_quotation_choice import serve
from radial.stream_subject_desk import Drawings
from radial.stream_folio import Folio


def test_checked_inputs(tmp_path):
    verify(CHECK)
    with pytest.raises(ValueError):
        verify("c" * 64)
    with pytest.raises((ValueError, OSError)):
        verify(CHECK, tmp_path)
    with pytest.raises(ValueError, match="standard decoding"):
        serve(
            N(choices={"guided": object()}),
            dict(author="guided", op="generate", route="reference", visible="mass"),
            None,
        )


@pytest.mark.parametrize("missing", [True, False])
def test_image_free_entry_and_changed_editor(missing):
    votes = np.zeros((WIDTH, 3), int)
    votes[1, 0] = 200
    votes[0, 1] = 200
    votes[2, 2] = 200
    initial = Choice("picture", (0.7, 0.2, 0.1), "pixels")
    events = []
    page = None if missing else N(head="A", pictures=())

    def consult(q):
        events.append("open")
        return N(page=page)

    selected = "picture" if missing else "field"

    def write(q, visit, *, edit, notify):
        events.append("answer")
        assert visit.page is page
        return N(answer=N(positions=()), items=(), edited=False)

    shared = N(
        agent=N(guard=RLock()),
        choose=lambda f: (initial, N(consult=consult)),
        members={selected: N(write=write)},
    )
    reader = Reader(shared, Art(votes))
    q = N(history=(), query=N(folio="pixels", view=N(text="A")), question=None)
    reply = reader.answer(q)
    assert reply.initial is initial and reply.selected.arm == selected
    assert reply.count == (None if missing else 0)
    assert not reply.drawings and not reply.changed and reply.original is None
    assert events == ["open", "answer"]
    if missing:
        with pytest.raises(ValueError, match="No entry"):
            reader.answer(q, drawings=Drawings("none", Folio(())))
        assert events == ["open", "answer", "open"]
