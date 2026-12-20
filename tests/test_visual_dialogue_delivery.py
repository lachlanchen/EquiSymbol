"""Run the release controller with small random test weights only."""

from pathlib import Path
from zipfile import BadZipFile
import pytest
from research.visual_dialogue import desk, interact
from test_visual_dialogue_web import writer as writer

pytest_plugins = ["test_visual_dialogue_session"]


def test_delivery(request, tmp_path):
    demo = request.getfixturevalue("writer")
    with desk.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Requires Chromium")
    demo.about = dict(
        model="fixture", source="private/fixture", parameters=1, device="cpu"
    )
    trial = desk.run(demo, tmp_path)
    assert trial["summary"]["exact"] == 0 and trial["summary"]["closed"] == 16
    assert all(r["text"] == "4" for r in trial["rows"])
    assert trial["reused"] and trial["same_upload"]
    assert len(trial["screens"]) == 4 and len(trial["controls"]) == 6
    bad = (tmp_path / "train-0-0.zip").read_bytes()
    with pytest.raises(BadZipFile):
        interact.unpack(bad[:80])


def test_delivery_books(request, tmp_path, monkeypatch):
    from equisymbol.visual_dialogue import (
        reference,
        library,
        volume,
        network,
        prompt,
        layout,
    )

    demo = request.getfixturevalue("writer")
    if not volume.CATALOGUE.exists():
        pytest.skip("Private book required")
    demo.about = dict(
        model="fixture", source="private/fixture", parameters=1, device="cpu"
    )
    with volume.library() as shelf:
        codes = demo.proc.tokenizer.encode("牛", add_special_tokens=False) + [
            prompt.END
        ]
        stop = iter(codes + [19, prompt.END] + codes * 3)
        local = iter([1, 0, 2, 0, 0, 3, 0])

        def head(model, x):
            h = x.new_zeros((1, 151936))
            h[:, next(stop)] = 1
            return h

        def quote(model, codes, x):
            h = x.new_zeros((1, 10))
            h[:, next(local)] = 1
            return h

        monkeypatch.setattr(network, "projector", head)
        monkeypatch.setattr(library, "score", quote)
        monkeypatch.setattr(
            layout,
            "read",
            lambda detector, pic: layout.Page.take(
                pic, [layout.Place((3, 3, 65, 61), 0, 0.7)]
            ),
        )
        lib = reference.Reader(demo, shelf, None, dict(arm="untouched", base="fixture"))
        rec = desk.run(demo, tmp_path, lib)
        assert len(rec["books"]) == 4 and rec["marks"] == 3 and not rec["screens"]
        assert (
            rec["states"]["opened"] == 4 and rec["books"][0]["discussion"]["marks"] == 1
        )
