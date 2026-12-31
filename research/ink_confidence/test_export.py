"""Actual native optical records. Preserve unencoded marks, unknowns and page coordinates."""

from pathlib import Path
from hashlib import sha256
import json
import io

import numpy as np
import pytest
from PIL import Image

from equisymbol import review_ink as reader, ink_confidence as measure, scan
from . import check, test_measure as data


def test_independent_features_and_prediction():
    words, page = data.fixture()
    s = measure.Signals.open(page, words)
    raw = {
        k: getattr(words, k).tolist()
        for k in ("scores", "runs", "lines", "probabilities", "boxes")
    }
    parsed = check.unpack(raw)
    rng = np.random.default_rng(39)
    for ix in range(len(page)):
        for end in range(ix + 1, len(page) + 1):
            target = data.pick(page, ix, end, rng.random())
            a = measure.measure(target, s)
            b = check.features(target, parsed)
            np.testing.assert_allclose(a, b, atol=1e-12)
            for k, n in measure.ARMS.items():
                state = dict(
                    center=rng.normal(size=n).tolist(),
                    scale=np.ones(n).tolist(),
                    names=list(measure.FEATURES[:n]),
                    weights=rng.normal(size=n + 1).tolist(),
                )
                p = measure.Predictor.restore(state, n)(a)
                assert p == pytest.approx(check.predict(state, b))


def page_fixture():
    words, p = data.fixture()
    ink = np.arange(26 * 64, dtype=np.uint8).reshape(26, 64)
    image = io.BytesIO()
    Image.fromarray(255 - ink).save(image, format="PNG")
    raw = image.getvalue()
    sheet = scan.Sheet.image(ink, words)
    reply = {**data.pick(p), **sheet.slice(0, 6)}
    return raw, reply


def test_original_and_unknown_repeat(tmp_path):
    raw, reply = page_fixture()
    question = reader.value("Find <letter> & read")
    assert reader.propose(dict(ink=0.8), reply)
    assert not reader.propose(dict(ink=0.79), reply)
    assert not reader.propose(dict(ink=0.92), {**reply, "camera": "lines"})
    report = dict(
        proposed={k: reply[k] for k in ("camera", "status", "locations")},
        scores=dict(ink=0.8),
        notice=reader.CAN_READ,
        scope=reader.SCOPE,
    )
    root = tmp_path / "answer"
    x = reader.export(root, question, reply, report, raw)
    assert reader.value(root / "question.eqg") == question
    assert reader.value(root / "source.eqg") == reply["original"]
    assert reader.value(root / "answer.eqg") == reply["visual"]
    assert x["strips"]["answer"]["text"] is None
    assert x["strips"]["answer"]["unidentified"] >= 1
    assert (root / "answer.signs").stat().st_size == 16 * len(reply["visual"])
    assert json.loads((root / "result.json").read_bytes()) == x
    assert all(
        sha256((root / k).read_bytes()).hexdigest() == h for k, h in x["files"].items()
    )
    html = (root / "index.html").read_text()
    assert "&lt;letter&gt;" in html and "<letter>" not in html
    assert html.count('class="box"') == 4
    with pytest.raises(FileExistsError):
        reader.export(root, question, reply, report, raw)
    with pytest.raises(ValueError):
        reader.value("")


def test_unknown_route_cannot_clear(tmp_path: Path):
    raw, _ = page_fixture()
    reply = dict(camera="lines", status="missing", stop="missing", text="")
    out = reader.export(
        tmp_path / "reply",
        reader.value("Which?"),
        reply,
        dict(
            proposed=reply,
            scores=dict(ink=0.0),
            notice=reader.CAN_READ,
            scope=reader.SCOPE,
        ),
        raw,
    )
    assert "answer" not in out["strips"] and "source" not in out["strips"]
    assert not reader.propose(dict(ink=1.0), reply)
    assert "No estimate" in (tmp_path / "reply/index.html").read_text()
