"""Paired address probabilities, directions and an actual unlabeled glyph hand-off."""

import math
from types import SimpleNamespace
import pytest
import torch
from equisymbol.linked_question import marks, insert, packet, read_pair
from radial.stream_folio import Folio, Glyph
from research.answer_bridge.learning import assignment
from research.answer_bridge.course import records
from research.reading_windows.build import windows


def test_probabilities_with_repeated_sites_and_different_windows():
    # Both questions own the same span candidates, but use different local frames.
    q = torch.tensor(
        [[0.21, 0.37, 0.42], [0.42, 0.14, 0.44], [0.55, 0.24, 0.21]], dtype=torch.double
    )
    q = q.log().requires_grad_(True)
    view = torch.tensor([[0.2, 0.8], [1.0, 0]], dtype=torch.double).log()
    m = torch.tensor([[0, 1], [2, -1]])
    good = torch.tensor([[0, 2], [-1, -1], [1, -1]])
    bad = torch.tensor([[-1], [0], [0]])
    r = SimpleNamespace(log_quote=q, log_view=view)
    loss, margin = assignment(r, m, good, bad)
    a = 0.2 * (0.21 + 0.42) * 0.24
    b = 0.8 * 0.42 * 0.55
    assert margin.item() == pytest.approx(math.log(a / b))
    assert loss.item() == pytest.approx(-math.log(a / (a + b)))
    loss.sum().backward()
    assert (
        torch.isfinite(q.grad).all()
        and q.grad[0, 0] < 0
        and q.grad[1, 0] > 0
        and q.grad[0, 1] == 0
    )
    assert torch.autograd.gradcheck(
        lambda v: assignment(SimpleNamespace(log_quote=v, log_view=view), m, good, bad)[
            0
        ],
        (q,),
    )
    flip = assignment(r, m, bad, good)[1]
    assert torch.allclose(flip, -margin)


def test_ownership_of_second_support_across_cuts():
    a = dict(
        id="x",
        first="first source",
        entity="source",
        second="a" * 800 + "red line red",
        final="red",
        whole="which",
        prompt="what",
        slot="on #1?",
    )
    b = dict(
        a,
        id="y",
        second="blue again blue" + "b" * 980,
        final="blue",
        slot="which one of #1?",
    )
    batch = list(records([a, b]))
    assert len(batch) == 6
    for r in batch:
        views, targets = windows(r)
        assert sum(map(len, targets)) == len(r["sites"])
        if "contrast" in r:
            assert len(views) > 1 and len(r["contrast"]) == 2
            assert all(
                r["passage"][i:j]
                == ("blue" if r["question"].startswith("on") else "red")
                for i, j in r["contrast"]
            )


def test_opaque_ink_through_wire():
    cells = Folio((Glyph(2, 1, bytes.fromhex("ff00ffff00ff00ff")),))
    q = insert("问 ", packet(cells), "?")
    got = marks(q.packet)
    assert (q.start, q.stop, q.length) == (2, 3, 4)
    assert got.cells[2] == cells.cells[0]
    assert marks(insert("", cells, "").packet) == cells
    assert marks(insert(packet(marks("What ")), marks("now"), "?").packet) == marks(
        "What now?"
    )
    assert marks(insert("x" * 255, marks("y"), "").packet) == marks("x" * 255 + "y")
    with pytest.raises(ValueError):
        insert("x" * 255, marks("y"), "?")
    with pytest.raises(ValueError):
        insert("x", Folio(()), "?")
    with pytest.raises(TypeError):
        insert("", "text", "")
    with pytest.raises(ValueError):
        insert("", b"broken", "")


def test_first_refusal_is_terminal():
    calls = []

    def read(p, q):
        calls.append(p)
        return SimpleNamespace(answer=None), None, None

    a, b, d = read_pair(SimpleNamespace(read=read), 1, "?", 2, "", "")
    assert calls == [1] and a[0].answer is None and b is d is None


def test_restore_original_direct_value_targets_keeps_the_windows():
    from research.answer_bridge.learning import restore_expression_labels
    from research.return_value.learning import Printed
    import numpy as np

    lesson = Printed.__new__(Printed)
    a = np.array([[3, 2], [9, 4]], dtype="i4")
    lesson.labels = a
    lesson.device = "cpu"
    lesson.expressions = torch.tensor([[4, 1], [4, 0]])
    lesson.target = torch.tensor([[3, 3], [9, 4]])
    with pytest.raises(ValueError):
        restore_expression_labels(lesson)
    assert lesson.labels is a
    lesson.target = torch.as_tensor(a, dtype=torch.long)
    restore_expression_labels(lesson)
    assert lesson.window_targets is a
    q = SimpleNamespace(documents=[1, 0])
    assert lesson.labels(q).tolist() == [[4, 0], [4, 1]]
