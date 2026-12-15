"""Round-trip predicates for the two name projections."""

from copy import deepcopy
import pytest

from research.verify_write_whole_ink import verify


def test_spelling_can_change_but_ink_must_not_change():
    rows = {}
    for label in ("bare", "wire", "optical", "unique"):
        read = (
            None
            if label in ("bare", "wire")
            else dict(method=label, text="乙" if label == "unique" else "甲")
        )
        rows[label] = (
            dict(
                readout=read,
                optical_weights=None,
                weights="control",
                end="eos",
                lookup=False,
                events=["draw"],
                sha256="same",
                layout=["q"],
                glyphs=1,
            ),
            b"alpha",
            ["draw"],
        )
    assert verify(rows)[1] == b"alpha"
    for key in ("end", "weights", "layout", "lookup", "events", "glyphs", "sha256"):
        broken = deepcopy(rows)
        broken["wire"][0][key] = "broken"
        with pytest.raises(AssertionError):
            verify(broken)
    broken = deepcopy(rows)
    broken["unique"] = (broken["unique"][0], b"beta", ["draw"])
    with pytest.raises(AssertionError):
        verify(broken)
