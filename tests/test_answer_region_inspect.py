from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from test_shared_reader import Letters
from test_diagram_coupling_emit import plane, small
from equisymbol.visual_dialogue import (
    shared_reader as sr,
    reading,
    network,
    layout,
    answer_region as r,
)
from equisymbol import inspect_answer as api
from equisymbol.visual_dialogue.workspace import decoded, encoded


@pytest.fixture
def scene(monkeypatch, tmp_path):
    torch.manual_seed(377)
    monkeypatch.setattr(sr.reading_field, "plane", plane)
    monkeypatch.setattr(sr.prompt.Plane, "prepare", staticmethod(plane))
    monkeypatch.setattr(r, "HEADS", 6)

    def restore(reader, arm):
        if arm == "original":
            return None, None
        return network.Update(reader.net.model, blocks=1, rank=2).requires_grad_(
            False
        ).eval(), arm

    monkeypatch.setattr(api.app, "restore", restore)
    model = small()
    base = sr.Reader(
        model,
        SimpleNamespace(tokenizer=Letters()),
        dict(
            arm="original",
            source="small",
            device="cpu",
            components={"backbone": 1000},
            parameters=1000,
        ),
        eye=object(),
    )
    folder = tmp_path / "answer-region"
    folder.mkdir()
    parent = tmp_path / "ink-prediction/fit-ink.json"
    parent.parent.mkdir()
    parent.write_text(json.dumps(dict(weights="ink", arm="ink")))
    path = folder / "weights.safetensors"
    receipt = folder / "fit.json"
    weights = {k: np.ones(r.length(k)) * 0.01 for k in r.ARMS}
    weights["paired"][0] = 12.0
    save_file(weights, path)
    receipt.write_text(
        json.dumps(
            dict(
                stage="fit",
                parameters={"paired": 17},
                weights=sha256(path.read_bytes()).hexdigest(),
                ink=sha256(parent.read_bytes()).hexdigest(),
            )
        )
    )
    monkeypatch.setattr(api.area, "MODEL", path)
    monkeypatch.setattr(api.area, "RECEIPT", receipt)
    engine = api.Inspection(base)
    assert engine.parameters > 1017
    assert engine.reader is engine.panel.reader
    assert engine.reader.net is engine._point.reader.net
    assert engine.reader.lock is engine._point.reader.lock
    assert base.about["arm"] == "original"
    q = reading.take("When?")
    sheet = reading.take(
        layout.Page.take(Image.new("RGB", (86, 104), (80, 130, 156)), ())
    )
    return engine, sheet, q


def test_single_backbone_carries_pixels_and_leaves_chat_alone(scene):
    engine, sheet, q = scene
    tab = api.room.Tab(engine.reader)
    tab.slot.update(page=sheet, question=q)
    start = tab.state()
    ordinary = engine.reader.photograph(
        q, page=sheet, sight=True, limit=5
    ).answer.record()
    events = []
    report = api.inspect(engine, tab, start | dict(op="locate"), events.append)[
        "record"
    ]
    assert report["area"] == 86 * 104 and len(report["tiles"]) == 1
    eq = report["tiles"][0]["packet"]
    img = Image.open(BytesIO(decoded(api.picture(eq)["value"])))
    np.testing.assert_array_equal(img.convert("RGB"), sheet.picture().convert("RGB"))
    assert report["digest"] == sha256(decoded(report["mask"])).hexdigest()
    assert events[0]["event"] == "reading"
    assert len(events) == report["answer"]["steps"] + 1
    assert not engine.panel.deltas["ink"].in_use
    compare = api.inspect(engine, tab, start | dict(op="compare"), events.append)[
        "record"
    ]
    assert len(compare["rows"]) == 6
    for row in compare["rows"]:
        a = row["answer"]
        assert reading.opaque(decoded(a["stream"])).fingerprint == a["hash"]
    assert tab.slot == dict(page=sheet, question=q) and tab.state() == start
    assert tab.chat.history is None and tab.reply is None
    assert (
        engine.reader.photograph(q, page=sheet, sight=True, limit=5).answer.record()
        == ordinary
    )
    assert not any(m.in_use for m in engine.panel.deltas.values() if m is not None)
    assert json.loads(json.dumps(report))["budget"] == 512
    assert json.loads(json.dumps(compare))["budget"] == 768


def test_stale_or_unpictured_question(scene):
    engine, sheet, q = scene
    tab = api.room.Tab(engine.reader)
    start = tab.state()
    with pytest.raises(ValueError, match="source"):
        api.inspect(engine, tab, start | dict(op="locate"), print)
    tab.replace("page", sheet)
    with pytest.raises(ValueError, match="changed"):
        api.inspect(engine, tab, start | dict(op="compare"), print)
    with pytest.raises(ValueError, match="Ask"):
        api.inspect(engine, tab, tab.state() | dict(op="locate"), print)
    tab.replace("question", sheet)
    report = api.inspect(engine, tab, tab.state() | dict(op="compare"), lambda _: None)[
        "record"
    ]
    assert len(report["rows"]) == 3 and report["status"] != "crossed"
    with pytest.raises(ValueError, match="one glyph"):
        api.picture(encoded(q.assets()["glyphs.eqg"]))


def test_callback_failure_always_removes_delta(scene):
    engine, sheet, q = scene
    attachment = engine.panel.deltas["ink"]

    def reject(*_):
        assert attachment.in_use
        raise ValueError("stop here")

    with pytest.raises(ValueError, match="stop here"):
        engine.locate(q, sheet, reject)
    assert not attachment.in_use
    assert not any(m._forward_hooks for m in engine.reader.net.model.modules())


def test_overlay_is_display_only():
    source = Image.new("RGB", (37, 42), "red")
    values = np.zeros((42, 37), dtype="uint8")
    values[:24, :11] = 255
    raw = api.png(Image.fromarray(values))
    original = source.tobytes()
    picture = Image.open(BytesIO(api.highlight(source, raw)))
    assert picture.getpixel((0, 2)) == (255, 0, 0)
    assert picture.getpixel((34, 22)) != (255, 0, 0)
    assert source.tobytes() == original
    with pytest.raises(ValueError, match="geometry"):
        api.highlight(source, api.png(Image.new("L", (10, 10))))
