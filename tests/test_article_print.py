"""Print layout and pixel fidelity without any training or evaluation record."""

import io

import numpy as np
from PIL import Image
import pytest

from research.answer_transfer.printer import Typesetter, GAP
from research.reading_across_pages.paper import Press


def test_registered_layout_and_fallback():
    press = Press()
    reference = Typesetter("en")
    t, body = "Ocean", "A very long title could occupy the first line. " + ("Water in motion. " * 25)
    a = press.layout(t, body)
    first, _ = reference.print(t)
    second, _ = reference.print(body)
    assert a.height == second.height + GAP
    assert np.array_equal(np.array(first)[:GAP], np.array(a)[:GAP])
    assert np.array_equal(np.array(second)[22:], np.array(a)[GAP + 22 :])
    png, size = press.article("河流", body + "𓈖")
    with Image.open(io.BytesIO(png)) as p:
        assert list(p.size) == size
        assert p.mode == "L"
    assert all(press.counts[k] for k in ("serif", "alternate", "digital"))
    assert sum(press.counts.values()) == len(t) + len(body) * 2 + 3


def test_changed_page_has_no_fallback():
    from research.reading_across_pages.paper import pictures

    class Wrong:
        def read(self, entry):
            return b"changed"

    with pytest.raises(ValueError, match="mismatch"):
        pictures(Wrong(), dict(images=[dict(member="a", sha256="0" * 64)]))
