from equisymbol import read_gap as api
from equisymbol.visual_dialogue.gap_reader import GapReader, Shape
import torch
import numpy as np
import pytest
from equisymbol import read_phrase as phr


def small():
    s = Shape(width=32, heads=4, blocks=2, classes=6, hidden=64, steps=8)
    words = "水山火一二"
    views = np.asarray(
        [[api.g.forms(api.g.stamp(c, f)) for c in words] for f in (0, 1)]
    )
    palette = api.g.Palette(
        [0, *map(ord, words)], np.pad(views, ((0, 0), (1, 0), (0, 0), (0, 0)))
    )
    model = GapReader(s)
    with torch.no_grad():
        model.output.bias[1] = 1.9
    return api.Reader(model, palette)


def test_strip_return_preserve_unknown_and_context():
    m = small()
    line = m.view("text", "山□□一")
    bank = [m.view("text", "一二"), m.view("text", "水山")]
    result, word, summary = phr.complete(m, line, bank)
    j = summary["selected"] - 1
    assert word == bank[j].marks and result.cells[1:3] == word.cells
    assert (
        result.cells[0] == line.marks.cells[0]
        and result.cells[-1] == line.marks.cells[-1]
    )
    assert phr.complete(m, m.view("text", "山林林一"), bank, 2) == (
        result,
        word,
        summary,
    )
    with pytest.raises(ValueError):
        phr.complete(m, m.view("text", "□一□"), bank)
    with pytest.raises(ValueError):
        phr.complete(m, line, bank + [m.view("text", "一")])
    with pytest.raises(ValueError):
        phr.complete(m, line, bank, 4)


def test_optical_collision_visible_while_returning_actual_shapes():
    m = small()
    origin = m.view("text", "火□水")
    choice = [m.view("text", "甲"), m.view("text", "乙")]
    answer, phrase, diagnostics = phr.complete(m, origin, choice)
    assert diagnostics["missing_in_choices"] and diagnostics["collisions"] == [[1, 2]]
    assert diagnostics["tie"] and diagnostics["selected"] == 1
    assert phrase.cells[0] == answer.cells[1] == choice[0].marks.cells[0]


def test_selected_field_and_centre():
    marks = list("abcdefghijklmnopqrst")
    a = {x: i + 1 for i, x in enumerate(marks)} | {"": 0}
    assert phr.field(marks, 6, 4, 8, a) == [4, 5, 0, 0, 0, 0, 10, 11]
    assert phr.field(marks, 1, 2, 8, a) == [21, 21, 21, 0, 0, 3, 4, 5]
    assert phr.field(marks, 19, 2, 8, a) == [16, 17, 18, 0, 0, 21, 21, 21]
