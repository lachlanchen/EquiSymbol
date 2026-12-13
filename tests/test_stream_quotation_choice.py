from types import SimpleNamespace as NS
import pytest

from radial.stream_drawing_desk import Link
from radial.stream_quotation_choice import share, serve


def make():
    original, agent = object(), object()
    link = Link("pin", object(), object(), dict(reference=original))
    desk = NS(
        agent=agent,
        signs=link,
        choices={},
        writers=dict(reference=original, other="retain"),
        optical_decoders=dict(reference=object()),
        signature="frozen",
    )
    reader = NS(agent=agent)
    view = share(desk, reader, "model")
    desk.choices["excerpts"] = view
    return desk, view, reader


def test_shared_state_is_frozen():
    desk, view, reader = make()
    assert desk.agent is view.agent
    assert view.writers["other"] == "retain"
    assert desk.writers["reference"] is not reader and view.writers["reference"] is reader
    assert not view.choices
    assert view.optical_decoders["reference"] is None and desk.optical_decoders["reference"]
    assert (
        view.signature != desk.signature and share(desk, reader, "changed").signature != view.signature
    )
    assert view.signs.book is desk.signs.book
    assert view.signs.readers["reference"].writer is reader
    assert desk.signs.readers["reference"] is desk.writers["reference"]
    with pytest.raises(ValueError):
        share(desk, NS(agent=None), "wrong")


def test_variant_requires_deliberate_choice():
    desk, view, _ = make()
    emitted = []

    def inspect(obj, send):
        assert "author" not in obj
        send(dict(event="marks"))
        send(dict(event="result", output="original"))

    view.handle = inspect
    ask = dict(op="generate", route="reference", author="excerpts")
    serve(desk, ask, emitted.append)
    assert emitted == [
        dict(event="marks"),
        dict(event="result", output="original", author="excerpts", author_model=view.signature),
    ]
    assert "author" in ask
    for case in (
        dict(author=[]),
        dict(author=None),
        dict(author="other"),
        dict(op="inspect"),
        dict(route="native"),
    ):
        with pytest.raises(ValueError):
            serve(desk, dict(ask, **case), emitted.append)
    assert len(emitted) == 2
