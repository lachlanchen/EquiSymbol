"""Replay selection without opening any real reference."""

from collections import Counter
from copy import deepcopy
import numpy as np
from PIL import Image
import pytest

from equisymbol.document_eye import field_sight as vision, field_directory as d
from research.printed_fields import seal, control


def model_book():
    rng = np.random.default_rng(0x34229)
    fields = tuple(
        vision.Field(
            1 + i // 24, (i % 16 + 1, 13, 62, 30), None, float(i % 3) * 0.1, 0.0
        )
        for i in range(72)
    )
    choices = rng.gamma(0.6, size=(72, 80, 27))
    choices /= choices.sum(-1, keepdims=True)
    x = choices.astype(np.float16)
    return d.Directory(
        "a",
        "b",
        [dict(rgb=str(i), size=(100, 100)) for i in range(4)],
        fields,
        x,
        d.masses(x),
    )


@pytest.mark.parametrize("page", [None, 1, 4])
@pytest.mark.parametrize("q", [b"\x01\x01\x04", b"", None])
def test_decisions_and_evidence(page, q):
    book = model_book()
    law = d.kernel.hard_law(q, 27) if q is not None else book.probs[4].astype(float)
    query = d.Request(Image.new("RGB", (18, 12)), law, seal.collapse(law))
    outcome, trace = book.ask(query, page, d.METHODS, trace=True)
    arms = {}
    for name, pick in outcome.items():
        data = book.record(query, pick)
        if pick.index is None:
            data.update(stop="empty", packet=None)
        arms[name] = data
    route = dict(table=trace, arms=arms, selection_s=1.0)
    tally = Counter()
    seal.audit_table(book, book.readings, law, page, route, tally)
    assert (
        tally["decisions"] == 3 and tally["candidates"] == {None: 64, 1: 24, 4: 0}[page]
    )
    bad = deepcopy(route)
    bad["arms"]["fixed"]["match"]["score"] += 0.1
    with pytest.raises(AssertionError):
        seal.audit_table(book, book.readings, law, page, bad, Counter())


def test_old_pair_order():
    x = np.array([4.0, -np.inf, 1.0, 4.0])
    y = np.array([0.8, 0.1, 0.9, 0.9])
    for u in (x, -np.inf * np.ones_like(x)):
        np.testing.assert_array_equal(
            seal.second_law(u, y), control.combine(u, y, y)[3]
        )
