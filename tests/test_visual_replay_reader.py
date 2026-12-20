from contextlib import contextmanager
import pytest
from equisymbol import reading as reader
from equisymbol.visual_dialogue import layout, reading
from radial.ilm.tokens import Pieces

pytest_plugins = ["test_visual_dialogue_session"]


def test_plain_conversation_and_unknown_input(caller, prepared, monkeypatch):
    caller.detector = layout.detector()
    caller.about = {"model": "random"}
    monkeypatch.setattr(reader.runtime, "load", lambda *args, **kwargs: caller)
    with reader.open_reader(model="predict") as model:
        assert model.books is None
        text = "Where is it?"
        a = model.ingest(text)
        b = reading.restore(a.assets())
        c = model.ingest(Pieces.external([b"Where ", b"is it?"]))
        assert a == b == c
        replies = [model.ask(q, limit=3) for q in (text, b, c)]
        assert all(x.glyphs.payload == replies[0].glyphs.payload for x in replies)
        im = layout.png(prepared.render())
        page = model.ingest(im)
        assert page.page.render().tobytes() == prepared.render().tobytes()
        assert (
            model.ask(im, limit=3).glyphs.payload
            == model.ask(page, limit=3).glyphs.payload
        )


def test_invalid_replay_does_not_load():
    for d, model in (("cpu", "predict"), ("0", "answers")):
        with pytest.raises(ValueError):
            with reader.open_reader(device=d, model=model, replay=True):
                pytest.fail("Invalid configuration")
    with pytest.raises(SystemExit):
        reader.main(["--port", "-8"])


@pytest.mark.parametrize("flags, mixed", [([], True), (["--no-interleave"], False)])
def test_cli(monkeypatch, flags, mixed):
    seen = []

    @contextmanager
    def server(**kwargs):
        seen.append(kwargs)

        class Loopback:
            def serve(self, port, *, interleave):
                seen.append((port, interleave))

        yield Loopback()

    monkeypatch.setattr(reader, "open_reader", server)
    reader.main(["--device", "0", "--books", "expanded", "--replay", *flags])
    assert seen == [
        dict(
            device="0",
            model="predict",
            books="expanded",
            replay=True,
            expected=None,
            print_mode="photo",
            selector=None,
        ),
        (8193, mixed),
    ]
