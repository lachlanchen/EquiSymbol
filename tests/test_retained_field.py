"""Retained pages must not own a reference into a mutable capture workspace."""

from types import SimpleNamespace
from PIL import Image
import numpy as np
import pytest
import torch
from equisymbol import retained_field as h
from radial.stream_folio import Folio, Glyph
from research.retained_field.run import characterize


def mark(value):
    return Glyph.from_image(Image.new("L", (6, 6), value))


class Sensor:
    device = torch.device("cpu")
    sparse = False
    register = (mark(5), mark(130))
    empty = torch.zeros(1, 4)
    shift = False

    def __init__(self):
        self.model = SimpleNamespace(
            prepare=lambda q: SimpleNamespace(working=SimpleNamespace(visual=q))
        )

    def _moments(self, states, spaces, query, keep, recover):
        assert not spaces.any() and states[0, 0] == 1
        transfer = np.zeros((3 + len(query), len(states)), dtype="f4")
        transfer[1] = [int(self.shift), 1]
        transfer[2] = 0.95
        transfer[3:] = [0.1, 0.9]
        return transfer, None, states

    def _question(self, q):
        n = len(q)
        return (
            np.zeros(n, "i4"),
            torch.zeros(n, dtype=torch.long),
            torch.ones(n, dtype=torch.bool),
            torch.ones(n, 4),
        )

    def attention(self, x, y, n):
        assert len(x) == n + 2 and y.shape == (n + 2, 18)
        return 0, 2, 0.98


def detect():
    crop = np.array([[1, 1, 7, 7], [9, 1, 14, 7]], "i4")
    x = torch.ones((2, 4))
    s = np.zeros(2, bool)
    page = h._detected(Sensor(), Image.new("L", (16, 9), 250), None, (crop, s, x))
    crop.fill(0)
    x.zero_()
    s.fill(True)
    return page


def test_camera_retains_only_owned_tensors_and_coordinates():
    page = detect()
    assert page.activation_bytes == 34 and len(page) == 2
    selected = page.ask(Folio((mark(5),))).answer
    assert selected.boxes == [[1, 1, 7, 7], [9, 1, 14, 7]]
    assert selected.visual.cells == Sensor.register
    assert selected.evidence.cells[1].width == 5
    assert selected.evidence.cells != selected.visual.cells


def test_edits_are_reversible_and_do_not_change_raw_evidence():
    q = Folio((mark(5), mark(5)))
    first = detect()
    other = first.replace(0, mark(45))
    replacement = other.ask(q).answer
    assert replacement.visual.cells[0] == mark(45)
    assert replacement.evidence.cells == first.ask(q).answer.evidence.cells
    assert (
        other.replace(0, None).ask(q).answer.visual.cells
        == first.ask(q).answer.visual.cells
    )
    assert first.glyphs().cells == Sensor.register


def test_reject_changes_in_physical_layer_and_overflow():
    page = detect()
    page.reader.shift = True
    with pytest.raises(ArithmeticError):
        page.ask(Folio((mark(5),)))
    with pytest.raises(ValueError, match="reading window"):
        page.ask(Folio((mark(5),) * h.MAX_CELLS))


def test_diagnostic_distinguishes_both_signatures():
    d = dict(
        camera="lines",
        previous="b",
        intermediate="a",
        retained="a",
        replay="a",
        old_table="v",
        new_table="w",
        activation_bytes=34,
    )
    r = dict(earlier="a", former="b", diagnostic=d, address="f")
    res = characterize([r, {"address": "g"}])
    assert res["requests"] == 1 and res["previous_reproduced"] == 1
    assert res["same_table"] == 0 and res["matches"] == dict(
        previous=0, intermediate=1, retained=1, replay=1
    )
