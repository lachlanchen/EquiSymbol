"""Tests of the actual public field interface requiring no evaluation data."""

import io
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol import field_system as m, scan_plane as p


def shape(name="s"):
    return Glyph(9, 8, b"\x80\x00\x67\xff" * 36 + b"\x00\x11\x00\xff" * 36, text=name)


def test_route_preserves_anonymous_nontext_without_decoding_a_name():
    class Gate:
        calls = 0

        def measure(self, raw):
            self.calls += 1
            return [-1, 1, 0][self.calls - 1]

    gate = Gate()
    marks = Folio((shape(), shape("x")))
    for v in (marks.framed(), Image.open(io.BytesIO(marks.framed()))):
        decision = m.interpret(v, gate)
        assert decision.camera == "marks" and decision.logit is None
        assert decision.source == marks.strip_labels()
    for direct in (marks, "汉字", b"eqglyph\x01", b"<tokens>"):
        assert m.interpret(direct, gate).source is direct
    assert gate.calls == 0
    image = Image.new("RGB", (150, 65), "white")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    # Neither the file type nor the prompt fixes the decision.
    for value, expected in [(image, "lines"), (buf.getvalue(), "scan"), (buf.getvalue(), "lines")]:
        assert m.interpret(value, gate).camera == expected
    assert gate.calls == 3


def test_external_symbols_restore_unknown_image_and_undo():
    page = m.Sheet.stream(Folio((p.atlas()[5], shape())))
    root = m.Open(None, "scan", 3.0, page)
    before = root.slice(0, 2)
    assert p.terminal(p.project(before.cells))[-1] == p.UNKNOWN
    edit = root.replace(1, p.atlas()[8])
    assert edit.slice(0, 2, original=True) == before == root.slice(0, 2)
    assert edit.slice(0, 2).cells[1] == p.atlas()[8].anonymous()
    assert edit.replace(1, None).slice(0, 2) == before
    pieces = list(edit.pieces(1, original=True))
    assert len(pieces) == 2 and pieces[1] == Folio((shape().anonymous(),))
    packet = p.project(before.cells)
    with pytest.raises(ValueError):
        m.Sheet.codes(packet)
    packet[:, 4:35] *= -1
    recovered = m.Sheet.codes(packet, missing=before)
    assert recovered.slice(0, 2)["visual"] == before
    with pytest.raises(ValueError):
        edit.replace(-1, None)
    with pytest.raises(ValueError):
        list(edit.pieces(True))


def test_strict_model_restores(tmp_path):
    store = tmp_path / "state"
    store.write_bytes(b"asset")
    manifest = tmp_path / "model.json"
    spec = dict(
        format=m.FORMAT,
        eye=m.CAMERA_SHA,
        printed=p.signature(p.atlas()),
        files={name: dict(path="state", sha256="f" * 64, bytes=5) for name in m.WEIGHTS},
    )
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Unknown"):
        m._assets(manifest, "x")
    with pytest.raises(ValueError, match="duplicate"):
        m._assets(manifest, sha256(manifest.read_bytes()).hexdigest())
    weights = m.Layout().state_dict()
    assert not m._state(m.Layout(), weights).training
    for bad in (torch.ones(2), weights["pick.bias"].double(), weights["pick.bias"] * float("nan")):
        with pytest.raises(ValueError, match="Incomplete"):
            m._state(m.Layout(), weights | {"pick.bias": bad})


def test_shared_parameter_identity_is_required():
    shared = SimpleNamespace(layer=object(), eye=object())
    lm = SimpleNamespace(context=shared)
    copied = SimpleNamespace(net=SimpleNamespace(base=object()), context=shared)
    with pytest.raises(ValueError, match="share"):
        m.OneField(lm, copied, None)


def test_no_fallback_on_failure():
    class Failed:
        def prepare(self, q):
            return q

        def observe(self, *args, **kwargs):
            raise ValueError("No visible line")

    model = object.__new__(m.OneField)
    model.lines = Failed()
    model.lines.model = model.lines
    model.layout = SimpleNamespace(measure=lambda x: -1.0)
    out = model.read("Who?", Image.new("L", (110, 35), "white"))
    assert out == dict(
        camera="lines", logit=-1.0, status="No visible line", text="", unknown=[], stop="missing"
    )
    model.layout = SimpleNamespace(measure=lambda x: 1.0)
    model.scans = SimpleNamespace(
        ask=lambda q, x, erased=False: dict(text="", stop="missing", status="no_words")
    )
    out = model.read("Who?", Image.new("L", (110, 35), "white"))
    assert out["camera"] == "scan" and out["stop"] == "missing" and out["status"] == "no_words"
