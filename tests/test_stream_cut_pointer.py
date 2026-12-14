from dataclasses import replace
import numpy as np
import pytest
from radial.stream_selection_base import lexicon
from radial.stream_cut_pointer import resolve_exact
from radial.stream_pointer_vision import INDEX, spell
from radial.stream_folio import Glyph


def test_ignore_names_restore_only_same_pixels():
    _, joint = lexicon()
    letter = joint.alphabet.spelling.cell("木")
    pixel = bytearray(letter.rgba)
    pixel[3] ^= 1
    forged = Glyph(32, 32, bytes(pixel), text="木")
    assert joint.known(forged) is None
    fake = replace(letter, text="火", suggested="火")
    missing = joint.alphabet.spelling.cell("子")
    cells = [fake, forged, missing]
    original = np.asarray([(0, 0.75, 0.1)] * 4, dtype=INDEX)
    out = resolve_exact(joint, "火木", cells, np.asarray([1, 2, 3, 1]), original)
    assert spell("火木", out) == "木火火木"
    assert spell("火木", original) == "火火火火"
    assert np.all(out["confidence"] == [1, 0.75, 0.75, 1]) and out[3]["second"] == 0
    with pytest.raises(ValueError):
        resolve_exact(joint, "火木木", cells, np.asarray([1, 2, 3, 1]), original)
    for i in (0, 4):
        with pytest.raises(ValueError):
            resolve_exact(joint, "火木", cells, np.asarray([1, 2, 3, i]), original)
