from copy import deepcopy
from collections import Counter
from time import perf_counter
from zipfile import ZipFile
from io import BytesIO
import math

from PIL import Image
import torch
import orjson
import pytest

from research.ink_in_context import produce as p, close
from equisymbol.visual_dialogue import ink_slots as s, visual_quote as v


def test_controlled_tie():
    record = dict(logs=2 * [-math.log(2)], pick=0, stop="complete")
    assert close.decision(record, 2) == 0
    for item in (
        dict(pick=1),
        dict(logs=[-0.2, -0.3]),
        dict(stop="other"),
        dict(logs=[0, float("-inf")]),
    ):
        with pytest.raises(ValueError):
            close.decision(record | item, 2)


@pytest.mark.parametrize("blank", [False, True])
def test_pixels_or_abstention(monkeypatch, blank):
    page = Image.new("L", (72, 25), 255)
    slots = []
    if not blank:
        for j in range(2):
            r = (7 + 22 * j, 2, 18 + 22 * j, 16)
            page.paste(80 + 50 * j, r)
            slots.append(s.Slot(r, (2, 16), 2.0))
    reader = v.Head(width=7, features=3)

    class Fake:
        def features(self, *args):
            return torch.zeros(1, 1, 7), torch.zeros(1, len(slots), 7), 12

    monkeypatch.setattr(p.ctx.Sheet, "prepare", lambda *args: Fake())
    monkeypatch.setattr(s, "locate", lambda *args: slots)
    monkeypatch.setattr(p.machine, "now", perf_counter)
    monkeypatch.setattr(p, "fetch", lambda *args: page)
    row = dict(asks=["One", "Two"], views={"second": "page"})
    heads = dict(predict=reader, prior=reader, place=reader)
    with ZipFile(BytesIO(), "w") as z:
        detail = p.decide(page, "second", row, None, None, None, heads, z)
        answers = dict(methods=dict(second=orjson.loads(orjson.dumps(detail))))
        counts = Counter()
        sink = set()
        close.check(row, answers, "second", {}, z, sink, counts)
        assert counts["calls"] == 4 and counts["arms"] == 10
        assert counts["prefixes"] == (0 if blank else 4)
        assert set(z.namelist()) == sink
        bad = deepcopy(answers)
        bad["methods"]["second"]["views"]["frame"][1]["arms"]["place"]["pick"] = 1
        with pytest.raises(ValueError):
            close.check(row, bad, "second", {}, z, set(), Counter())
        if not blank:
            bad = deepcopy(answers)
            m = bad["methods"]["second"]
            m["views"]["raw"][0]["arms"]["appearance"]["png"] = m["frame"]
            with pytest.raises(ValueError):
                close.check(row, bad, "second", {}, z, set(), Counter())
