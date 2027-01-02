"""Check paragraph selection and file handling with no deployed checkpoints."""

import numpy as np
from pathlib import Path
from PIL import Image
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from equisymbol.mixed_quotes import studio, release, script, choice, __main__ as cli


def test_no_camera_for_typed_or_stream():
    fake = Mock()
    for k in ("食", Path("path.eqg"), b"eqread01", Path("page.json"), [1]):
        assert studio.choose_camera(fake, k) == ("rows", None)
    assert not fake.raw.called


def test_optical_routing(tmp_path):
    path = tmp_path / "screen.png"
    photo = Image.new("L", (24, 24), 230)
    photo.save(path)
    for n, name in ((0, "letters"), (1, "strokes"), (-1, "letters")):
        state = choice.Weight(
            np.zeros(script.N), np.ones(script.N), np.r_[np.zeros(script.N), n]
        )
        assert (
            studio.choose_camera(state, path)
            == studio.choose_camera(state, photo)
            == (name, float(n))
        )


def test_files_without_weights(monkeypatch):
    monkeypatch.setattr(release, "CHOICE", None)
    with pytest.raises(ValueError):
        studio.Paragraph(Mock())


def test_keep_old_inference(monkeypatch):
    monkeypatch.setattr(release, "weights", lambda: (None, None))
    base = Mock()
    new = studio.Paragraph(base)
    out = new.submit("words", "translate", layout="rows")
    assert out is base.submit.return_value
    with pytest.raises(ValueError):
        new.submit("words", "translate")


def test_explicit(monkeypatch):
    def inputs(argv):
        standard = "--layout" in argv
        return (
            "ar",
            "ask",
            SimpleNamespace(layout="letters" if standard else None, mode="answer"),
        )

    monkeypatch.setattr(cli.old, "parse", inputs)
    monkeypatch.setattr(release, "RECOMMENDED", False)
    assert cli.parse(["--paragraph"])[2].layout == "paragraph"
    assert cli.parse([])[2].layout is None
    with pytest.raises(SystemExit):
        cli.parse(["--layout", "letters", "--paragraph"])
    monkeypatch.setattr(release, "RECOMMENDED", True)
    assert (
        cli.parse([])[2].layout == "paragraph"
        and cli.parse(["--layout", "letters"])[2].layout == "letters"
    )
