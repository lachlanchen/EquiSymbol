"""An unfamiliar sign must survive even when the spelling is incomplete."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from equisymbol import photographs as app
from equisymbol.uncertain_page import Field, Reply
from radial.stream_folio import Folio
from radial.ilm.language import Lens


def test_transfer_without_borrowing_a_character_code(monkeypatch):
    source = Image.new("RGB", (26, 17), "white")
    ImageDraw.Draw(source).line([(2, 15), (4, 2), (20, 7), (14, 4)], fill="black", width=2)
    field = Field(
        source,
        np.array([[0, 0, 10, 17], [10, 0, 26, 17]]),
        np.array([-1, -1]),
        np.array([0.22, 0.34]),
        (),
    )
    view = app.eyes.Reading(field, None, None, None)
    chosen = field.stream(1, 2)
    reply = Reply(chosen, chosen, 1, 2, 0.5, field)
    model = SimpleNamespace(inventory=lambda: {"total": 1})
    monkeypatch.setattr(Reply, "spelling", lambda self: Lens((None,)))

    def measure(m, q, p, *, fixed):
        assert m is model and q == b"question" and p == b"page" and fixed
        return SimpleNamespace(answer=lambda: reply, question=view, page=view, estimates=None)

    monkeypatch.setattr(app.eyes, "pair", measure)
    archive, result = app.examine(model, b"question", b"page", mode="point", codes=True)
    y = result["answer"]
    assert y["boxes"] == [[10, 0, 26, 17]]
    assert y["spelling"]["text"] is None and y["spelling"]["tokens"] is None
    assert y["spelling"]["holes"] == (0,) and not any(x.endswith(".walsh") for x in archive.files)
    for k in ("observed", "working"):
        assert Folio.join(archive.files[f] for f in y[k]["frames"]) == chosen


def test_reject_empty_sources_or_bad_method(tmp_path):
    p = tmp_path / "empty.png"
    p.touch()
    with pytest.raises(ValueError):
        app.read(p)
    with pytest.raises(ValueError):
        app.examine(None, b"", b"", mode="text")
    with pytest.raises(TypeError):
        app.examine(None, "who?", b"", mode="paired")
