"""Exercise the live gateway including guessed writing and physically wrong guesses."""

from hashlib import sha256
import json
import pytest
from PIL import Image
from radial.stream_image_input import Lines
from radial.stream_vision import Row, Orientation
from equisymbol import reading as app, stream_room as room, reading_room as ui
from equisymbol.visual_dialogue import (
    layout,
    reading,
    perception,
    printed_question as q,
)

pytest_plugins = ["test_visual_dialogue_session"]


class Hypothesis:
    def __call__(self, pic):
        return Lines(
            "一",
            (Row("一", (10, 10, 50, 55), 0.6, ((20, 38, 0.6),), 1.0),),
            Orientation(),
            0.0,
        )


@pytest.fixture
def reader(caller):
    caller.detector = layout.detector()
    caller.about = dict(source="fixture", model="random", device="cpu")
    return app.Reader(caller, camera=perception.Camera(eye=q.Eye(Hypothesis())))


def photo():
    img = Image.new("RGB", (166, 66), "white")
    img.paste("black", (15, 12, 45, 46))
    return reading.png(img)


def test_automatic_conversion_never_overwrites_photograph(reader, tmp_path):
    raw = photo()
    inp = reader.ingest(raw)
    obs = reader.observe(raw)
    assert obs.marks.spelling() == "一"
    assert obs.cuts.spelling() is None
    assert obs.cuts != obs.marks and inp == obs.item
    first, info = reader.read_stream(inp, limit=3)
    assert info["print"]["used"] == "photo"
    rec, assets = first.export(reader.model)
    json.dumps(rec, allow_nan=False)
    assert rec["files"] == {k: sha256(v).hexdigest() for k, v in assets.items()}
    reading.exchange.save(tmp_path / "stream", rec, assets)
    assert reading.folder(tmp_path / "stream" / "question") == inp
    for v, t in [("crops", obs.cuts), ("proposed", obs.marks)]:
        assert reading.restore({"glyphs.eqg": assets["question/" + v + ".eqg"]}) == t
    assert (
        reading.restore({"glyphs.eqg": assets["answer.eqg"]}).glyphs == first.glyphs.ink
    )
    baseline = app.Reader(reader.model, camera=None).ask(raw, limit=3)
    assert baseline.result.answer.record() == first.result.answer.record()
    assert reader.ask("input", limit=2).optics == {}


def test_modes_reuse_the_same_answer_writer(reader):
    raw = photo()
    eye = reader.camera.eye
    for mode in q.VIEWS:
        reader.camera = perception.Camera(mode, eye=eye)
        turn, view = reader.read_stream(raw, limit=3)
        assert view["print"]["used"] == mode
        assert turn.question == reader.ingest(raw)
        assert turn.optics["question"].marks.spelling() == "一"
        target, real, _ = q.present(
            reader.model.proc, raw, turn.optics["question"].marks, mode
        )
        assert real == mode
        assert turn.result.prompt_positions == len(target.ids)
        if mode == "marks":
            assert (
                turn.result.answer.record()
                == reader.ask("一", limit=3).result.answer.record()
            )
        assert (
            reader.read_stream(raw, sight=True, limit=1)[1]["print"]["used"] == "photo"
        )
    page = reader.ask("input", page=raw, limit=2)
    assert page.page == page.optics["page"].item
    assert page.page.picture().tobytes() == reader.ingest(raw).picture().tobytes()
    assert reader.read_stream(raw, page=raw, limit=2)[1]["print"]["used"] == "photo"


def test_no_usable_spelling_returns_original(reader):
    class Empty:
        def __call__(self, pic):
            return Lines("", (), Orientation(), 0.0)

    reader.camera = perception.Camera("marks", eye=q.Eye(Empty()))
    a, s = reader.read_stream(photo(), limit=1)
    assert a.optics["question"].marks is None
    assert s["print"]["used"] == "photo" and s["print"]["fallback"]
    with pytest.raises(ValueError):
        reader.observe("abc")
    with pytest.raises(ValueError):
        reader.ask(photo(), limit=True)


def test_save_from_live_conversation(reader):
    chat = room.Chat(reader.model, reader.camera)
    first = dict(
        op="ask",
        question=dict(kind="image", value=ui.encoded(photo())),
        limit=2,
        **chat.state,
    )
    first.pop("page")
    reply = chat.process(first, lambda event: None)
    sheet = reply["answer"]["optics"]["question"]
    assert sheet["proposed"] == "一" and sheet["regions"]
    for field, src in (("question-proposed", "一"), ("question-crops", None)):
        raw = chat.process(dict(op="save", field=field, **chat.state), None)
        assert ui.unpack(reader.model, raw["input"]).spelling() == src
        with pytest.raises(ValueError):
            chat.process(
                dict(op="save", field=field, **(chat.state | dict(revision=0))), None
            )
    chat.close()
