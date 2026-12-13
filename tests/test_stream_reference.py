from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from PIL import Image

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec, END, V
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_local_words import realize
from radial.stream_mixed_writer import Step
from radial.stream_illustrated_writer import Consultation, Response, Turn
from radial.stream_reference import report, save, input_file


@pytest.fixture(scope="module")
def model():
    codec = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    return SimpleNamespace(joint=Joint(Alphabet.native(Spellings(Tiles.load()), codec)))


def specimen(m):
    x = Glyph.from_image(Image.new("RGBA", (22, 14), (68, 47, 34, 15)))
    y = Glyph.from_image(Image.new("RGBA", (22, 14), (68, 47, 34, 14)))
    j = m.joint
    bank = Folio((x, y))
    source = Folio((x, y, x))
    call = Turn(realize(j, Folio(()), (END,)), (), (), (), Folio(()), (), None)
    visit = Consultation(call, None, None)
    data = tuple(j.alphabet.encode("𒀭 \ufffc ")) + (V + 1, V, V + 1, END)
    turn = Turn(
        realize(j, bank, data),
        (V, V + 1, V),
        tuple(Step(i, a, -0.1, 0.8, (), ()) for i, a in enumerate(data)),
        (),
        bank,
        (0, 1, 2),
        source,
    )
    items = tuple(dict(stage=str(i), source="fixture", sha=g.digest) for i, g in enumerate(source.cells))
    return Response("fixture", visit, turn, items, False)


def test_true_addresses_preserve_alias_set_and_ignore_text_placeholder(model, tmp_path):
    a = specimen(model)
    r = report(a, detail=True)
    assert [q["references"] for q in r["selections"]] == [[1], [0, 2], [1]]
    assert r["steps"][-1]["action"] == END
    q = SimpleNamespace(
        seen=SimpleNamespace(folio=a.answer.source, view=SimpleNamespace(text="")), question=None
    )
    p = tmp_path / "out"
    obj = save(p, model, q, a, state={"backend": "test"})
    assert json.loads((p / "record.json").read_text())["files"] == obj["files"]
    assert (
        model.joint.read(input_file(p / "answer.eqg", model)).cells.fingerprint == a.visual.fingerprint
    )
    assert Image.open(p / "drawing-001.png").getpixel((0, 0)) == (68, 47, 34, 14)
    with pytest.raises(FileExistsError):
        save(p, model, q, a, state={})
    with pytest.raises(ValueError, match="address"):
        report(replace(a, answer=replace(a.answer, steps=(Step(0, V + 2, -1, 0.5, (), ()),))))


def test_refuses_an_unmatched_carrier(model):
    a = specimen(model)
    with pytest.raises(ValueError, match="Drawing identity"):
        report(replace(a, answer=replace(a.answer, prompt=(V + 1, V + 1, V))))


def test_browser_preserves_active_image_positions(model):
    from radial.stream_desk import mixed, decode
    from radial.stream_exchange import loads

    answer = specimen(model)
    q = object()
    seen = []

    def answer_once(asked, *, edit, notify):
        assert asked is q
        seen.append(edit)
        for s in answer.answer.steps:
            notify(s, answer.answer.bank.cells[s.action - V] if s.action >= V else None)
        return answer

    author = SimpleNamespace(answer=answer_once)
    options = dict(route="reference", bias={"occurrence": 0, "step": 0, "nats": 0.0})
    events = []
    a = mixed(author, q, None, options, model.joint, events.append, reference=True)
    assert len(seen) == 1
    assert a["choice"] == "reference" and a["citations"] is None
    assert a["trace"]["intervention"]["affected_steps"] == [0]
    assert [s["digest"] for s in events] == [s["sha"] for s in a["trace"]["selections"]]
    assert len(events) == 3 and len(a["thumbs"]) == 2
    raw = model.joint.read(loads(decode(a["output"]["eqg"]), model.joint))
    assert raw.cells.fingerprint == answer.visual.fingerprint
    with pytest.raises(ValueError, match="edited chart"):
        mixed(author, q, answer.visual, options, model.joint, events.append, reference=True)
