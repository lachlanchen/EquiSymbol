from types import SimpleNamespace
import torch
from torch import nn
import pytest
from radial import stream_selection_base, fill_glyphs as app, stream_page_fill as fill
from radial.stream_folio import Folio
from test_stream_page_fill import picture


@pytest.mark.parametrize("source", ["frames", "sheet", "type"])
def test_no_dictionary_needed_in_opaque_mode(source, tmp_path, monkeypatch):
    def denied(*a, **kw):
        raise AssertionError("Reading tables loaded for a picture-only call")

    monkeypatch.setattr(stream_selection_base, "lexicon", denied)
    monkeypatch.setattr(fill.Interpreter, "load", denied)
    torch.manual_seed(519)
    cfg = fill.Configuration(depth=2, channels=16, restore=32, hidden=80, heads=2)
    artist = fill.Restorer(
        nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 128)).eval(),
        fill.Context(cfg).eval(),
        fill.Paint(cfg).eval(),
    )
    monkeypatch.setattr(fill.Restorer, "load", lambda *a, **kw: artist)
    original = Folio(tuple(picture(i) for i in range(10)))
    app.encode(tmp_path / "original", original, None)
    target = tmp_path / "result"
    opts = dict(
        marker=None,
        source=None,
        composed=False,
        frames=None,
        stream=None,
        scan=None,
        text=None,
        holes="1,3",
        threshold=0.8,
        device="cpu",
        weights=None,
        read_sheet=None,
        illustrated=False,
        replay="fixture",
        output=target,
        pictures_only=True,
    )
    if source == "frames":
        opts.update(frames=sorted(tmp_path.glob("original-*.png")))
    if source == "sheet":
        opts.update(stream=tmp_path / "original.html")
    if source == "type":
        opts.update(text="visible", composed=True)
    result = app.run(SimpleNamespace(**opts))
    assert result["kind"] == "restored" and result["marks"] == 2 and "reading" not in result
    assert not list(target.glob("*.eqg"))
    restored = app.unpack((target / "answer.html").read_bytes())
    assert restored.take((1, 3)) == fill.page_of((target / "ink.png").read_bytes())
    if source != "type":
        assert all(v == original.cells[i] for i, v in enumerate(restored.cells) if i not in (1, 3))
