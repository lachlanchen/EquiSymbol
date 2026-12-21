from hashlib import sha256
from types import SimpleNamespace
import json
import numpy as np
import torch
from safetensors.numpy import save_file
from PIL import Image

from test_shared_reader import Letters
from test_diagram_coupling_emit import plane, small
from equisymbol.visual_dialogue import (
    shared_reader as sr,
    reading,
    layout,
    answer_region as r,
)
from equisymbol import answer_with_region as app
from research.answer_region import product, source


def test_optical_query_and_direct_match(tmp_path, monkeypatch):
    torch.manual_seed(182)
    monkeypatch.setattr(sr.reading_field, "plane", plane)
    monkeypatch.setattr(sr.prompt.Plane, "prepare", staticmethod(plane))
    monkeypatch.setattr(r, "HEADS", 6)
    monkeypatch.setattr(product, "PRIVATE", tmp_path / "answers")
    model = small()
    proc = SimpleNamespace(tokenizer=Letters())
    engine = sr.Reader(
        model,
        proc,
        dict(
            arm="ink", components={"camera": 10, "backbone": 150}, adapter_sha256="pin"
        ),
        eye=object(),
    )
    image = Image.new("RGB", (87, 109), (255, 143, 102))
    sheet = reading.take(layout.Page.take(image, ()))
    receipt = tmp_path / "region/fit.json"
    receipt.parent.mkdir()
    parent = tmp_path / "ink-prediction/fit-ink.json"
    parent.parent.mkdir()
    parent.write_text(json.dumps(dict(arm="ink", weights="pin")))
    weight = tmp_path / "response.safetensors"
    coefficients = {k: np.ones(r.length(k)) * 0.01 for k in r.ARMS}
    coefficients["paired"][0] = 8
    save_file(coefficients, weight)
    receipt.write_text(
        json.dumps(
            dict(
                stage="fit",
                parameters={"paired": 17},
                weights=sha256(weight.read_bytes()).hexdigest(),
                ink=sha256(parent.read_bytes()).hexdigest(),
            )
        )
    )
    monkeypatch.setattr(app, "MODEL", weight)
    monkeypatch.setattr(app, "RECEIPT", receipt)
    api = app.Point(engine)
    for typed in (False, True):
        q = "What?"
        req = r.request(proc, image, source.question(q), typed=typed)
        _, optics, shape = r.scan(model, req, answer=False)
        a, recorded, hw = r.scan(model, req, limit=5)
        assert hw == shape == (2, 2)
        np.testing.assert_array_equal(recorded, optics)
        (out,) = sr.ink_writer.write(model, [req], limit=5)
        assert a.record() == out.record()
        traced = api.ask(q, page=sheet, typed=typed, limit=5)
        assert traced.answer.record() == a.record()
        meta, mask, _ = product.ask(api, str(typed), q, sheet, typed=typed)
        assert meta["path"] == ("readback" if typed else "vision")
        assert mask == sha256(np.ones((109, 87), bool).tobytes()).hexdigest()
        assert meta["region"]["box"] == (0, 0, 87, 109)
        assert meta["model"]["components"]["answer_region"] == 17
