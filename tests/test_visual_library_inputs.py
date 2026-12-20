from test_visual_library import sign
from equisymbol.visual_dialogue import volume as v, columns, prompt
from research.visual_library import prepare as views
import pytest


def test_physical_answer():
    slots = (sign(1, "a"), sign(2, "b"))
    table = v.Table("A", slots)
    q = dict(address=[2, 1], marks=[s.ink.digest for s in reversed(slots)])
    assert views.targets(table, q, tuple(range(15, 25))) == (17, 16, 15)
    with pytest.raises(ValueError):
        views.targets(table.rotated(), q, tuple(range(15, 25)))


def test_complete_prompt():
    proc = views.views.processor()
    codes = columns.digits(proc.tokenizer)
    assert proc.tokenizer.decode(codes) == "0123456789"
    item = prompt.Plane.prepare(
        proc, sign(2, "test").ink.original().convert("RGB"), prompt.ASK
    )
    assert len(columns.query(proc, item).planes) == 1
    assert len(columns.query(proc, item, item).planes) == 2
