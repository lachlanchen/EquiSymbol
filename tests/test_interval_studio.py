from pathlib import Path
from hashlib import sha256
from PIL import Image
import pytest
import torch
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.field_studio.release import Modes
from equisymbol.field_studio import interface
from equisymbol.mixed_intervals import studio, edges


def sheet(seed):
    return Folio(
        tuple(
            Glyph.from_image(Image.new("RGBA", (3, 6), (k, seed, 19, 255)))
            for k in range(6)
        )
    )


def test_preserve_exact_ink_at_selected_address(monkeypatch):
    from equisymbol.letter_parts import port

    monkeypatch.setattr(port, "meaning", lambda _: None)
    a = PairedStrip(sheet(31), sheet(12))
    target = a.select(2, 4)
    meta = dict(
        packet=target.eqr,
        interval=dict(start=2, stop=4, probability=0.24, runner_up=0.18, count=21),
        text="\ufffc\ufffc",
        stop="interval",
        steps=18,
        page_marks=6,
        runs=4,
    )
    doc, log = studio.response(meta, a, "f" * 64)
    assert PairedStrip.loads(doc.eqr) == target
    assert (
        log["reply_sha256"] == log["citation_sha256"] == sha256(target.eqr).hexdigest()
    )
    assert log["bounds"] == [2, 4] and log["writing"]["intervals"] == [[2, 4]]
    assert log["reader_text"] == log["viewer_text"] == meta["text"]
    for k, v in [
        ("packet", a.select(1, 3).eqr),
        ("stop", "eos"),
        ("page_marks", 5),
        ("interval", {**meta["interval"], "count": 20}),
    ]:
        with pytest.raises(ValueError):
            studio.response({**meta, k: v}, a, "f" * 64)
    with pytest.raises(ValueError):
        studio.response(meta, PairedStrip(sheet(11), a.reading), "f" * 64)


def test_reader_state_shape_and_type(monkeypatch):
    from equisymbol.studio_ink import assets

    ref = edges.Reader()
    state = ref.state_dict()
    monkeypatch.setattr(assets, "tensors", lambda p, k: state)
    model = studio.attach("cpu", "f" * 64)
    assert not model.training and all(not x.requires_grad for x in model.parameters())
    assert torch.equal(model.bias, ref.bias)
    state["bias"] = ref.bias.to(torch.float16)
    with pytest.raises(ValueError):
        studio.attach("cpu", "f" * 64)


def test_terminal_selection(monkeypatch):
    monkeypatch.setattr(studio, "STATE", None)
    with pytest.raises(ValueError):
        studio.features()
    monkeypatch.setattr(studio, "STATE", "a" * 64)
    monkeypatch.setattr(studio.release, "ACTIVE", Modes(paths=True))
    f = studio.features()
    assert f.mixed and f.paths and not f.direct
    assert not studio.release.ACTIVE.mixed


def test_explanation_matches_new_reader(monkeypatch):
    monkeypatch.setattr(interface.page, "script", lambda raw: raw)
    code = interface.client(
        b"", Modes(mixed=True, paths=True), studio.Study.paragraph_panel
    )
    assert b"region-summary" in code and b"mixed-decision" not in code
    assert Path(studio.Study.paragraph_panel).read_bytes() in code
